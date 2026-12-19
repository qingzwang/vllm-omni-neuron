# SPDX-License-Identifier: Apache-2.0
"""Speech stages on their own NeuronCores ("split" deployment).

With a second chip, the talker, code predictor and code2wav do not have to share the
thinker's cores (where they take about half of every engine step under load). Here they run
in a separate group of processes, the *speech server*, on other cores, and advance
continuously instead of a few frames per thinker step::

    thinker (vLLM, cores 0-3) --- prompt ids + multimodal hidden rows, new tokens ---> speech
    server (cores 4-7)  --- audio chunks, completion ---> thinker rank 0 -> scheduler

Only thinker rank 0 talks to the server, over one local socket
(``multiprocessing.connection``). Per request it sends the prompt ids and the captured
layer-``accept_hidden_layer`` rows of the multimodal tokens once (after prefill), then the
sampled token ids every step; the server sends back float32 audio chunks.

Run the server first (it compiles its graphs on the first start, then serves forever)::

    python -m qwen3_omni_neuron.speech_remote --model /path/to/Qwen3-Omni-30B-A3B-Instruct \\
        --devices 4,5,6,7 --port 29655 --deploy-config configs/qwen3_omni_neuron_split.yaml

and set ``qwen3_omni_speech.remote: "127.0.0.1:29655"`` in the thinker's deploy config.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from multiprocessing.connection import Client, Listener

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

AUTHKEY = b"qwen3-omni-neuron-speech"
STAGE_ROWS = 32768  # multimodal rows per request the server stages (<= max_model_len)


def parse_address(addr: str) -> tuple[str, int]:
    host, _, port = str(addr).rpartition(":")
    return (host or "127.0.0.1", int(port))


def _np_bf16(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.int16).numpy().tobytes()


def _rows_bytes(rows) -> bytes:
    return _np_bf16(rows) if rows is not None and rows.shape[0] else b""


def _from_bf16(b: bytes, n: int, h: int) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(b, np.int16).copy()).view(torch.bfloat16).view(n, h)


# ---------------------------------------------------------------------------
# Thinker side (rank 0 of the vLLM worker group)
# ---------------------------------------------------------------------------


class _RowGather(nn.Module):
    def forward(self, buf, rows):
        return buf.index_select(0, rows)


class RemoteSpeechClient:
    """Thinker rank 0's end of the link: sends session inputs, collects audio."""

    PROJ_BUCKETS = (64, 256, 1024)

    def __init__(self, address: str, device, connect_timeout_s: float = 7200.0):
        from vllm_neuron import envs

        self.address = parse_address(address)
        self.device = device
        self.gather_c = torch.compile(
            _RowGather(), backend=envs.get_compile_backend_name(), fullgraph=True, dynamic=False
        )
        self.conn = None
        self.connect_timeout_s = connect_timeout_s
        self.out: list = []  # messages queued for the next flush

    def connect(self) -> None:
        deadline = time.time() + self.connect_timeout_s
        while True:
            try:
                self.conn = Client(self.address, authkey=AUTHKEY)
                break
            except (ConnectionRefusedError, OSError):
                if time.time() > deadline:
                    raise
                time.sleep(2)
        logger.info("Qwen3-Omni: connected to the speech server at %s:%d", *self.address)
        # the server answers once its graphs are warm
        msg = self.conn.recv()
        assert msg == ("ready",), msg

    def warmup(self, buf: torch.Tensor) -> None:
        for nb in self.PROJ_BUCKETS:
            self.gather_rows(buf, [0] * nb)

    def gather_rows(self, buf: torch.Tensor, rows: list[int]) -> torch.Tensor:
        """Capture-buffer rows -> host bf16 [len(rows), H]."""
        outs, start, big = [], 0, self.PROJ_BUCKETS[-1]
        while start < len(rows):
            k = min(big, len(rows) - start)
            nb = next(b for b in self.PROJ_BUCKETS if b >= k)
            idx = torch.full((nb,), buf.shape[0] - 1, dtype=torch.int32)
            idx[:k] = torch.tensor(rows[start : start + k], dtype=torch.int32)
            with torch.no_grad():
                outs.append(self.gather_c(buf, idx.to(self.device)).cpu()[:k])
            start += k
        return torch.cat(outs) if outs else torch.zeros(0, buf.shape[1], dtype=buf.dtype)

    # -- messages
    def add(
        self, rid, prompt_ids, first_token, speaker, max_frames, sampling: dict, mm_pos, rows, grids
    ):
        self.out.append(
            (
                "add",
                rid,
                list(prompt_ids),
                int(first_token),
                speaker,
                int(max_frames),
                sampling,
                list(mm_pos),
                _rows_bytes(rows),
                grids,
            )
        )

    def begin(self, rid, prompt_ids, speaker, max_frames, sampling: dict, grids) -> None:
        """Open a session when the request's prefill starts (talker prefill follows it)."""
        self.out.append(("begin", rid, list(prompt_ids), speaker, int(max_frames), sampling, grids))

    def part(self, rid, upto, mm_pos, rows) -> None:
        """The thinker ran prompt positions [0, upto); rows: their new multimodal rows."""
        self.out.append(("part", rid, int(upto), list(mm_pos), _rows_bytes(rows)))

    def final(self, rid, first_token, mm_pos, rows) -> None:
        self.out.append(("final", rid, int(first_token), list(mm_pos), _rows_bytes(rows)))

    def tokens(self, rid, toks) -> None:
        self.out.append(("tok", rid, [int(t) for t in toks]))

    def finish(self, rid) -> None:
        self.out.append(("fin", rid))

    def drop(self, rid) -> None:
        self.out.append(("drop", rid))

    def flush(self) -> None:
        if self.out:
            self.conn.send(self.out)
            self.out = []

    def receive(self, wait_s: float = 0.0):
        """-> (audio {rid: bytes}, done [rid]) from everything the server sent so far."""
        audio, done = {}, []
        timeout = wait_s
        while self.conn.poll(timeout):
            for m in self.conn.recv():
                if m[0] == "audio":
                    audio[m[1]] = audio.get(m[1], b"") + m[2]
                elif m[0] == "done":
                    done.append(m[1])
            timeout = 0.0
        return audio, done


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


def _speech_section(path: str | None) -> dict:
    if not path:
        return {}
    import yaml

    with open(path) as f:
        d = yaml.safe_load(f)
    for st in d.get("stages", []) or []:
        sec = ((st.get("additional_config") or {}).get("qwen3_omni_speech")) or {}
        if sec:
            return dict(sec)
    return {}


def _init_worker(args, rank: int, world: int, dist_port: int):
    """A NeuronWorker that only initializes the device and the TP group of the server."""
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=args.model,
        tensor_parallel_size=world,
        max_model_len=4096,
        max_num_seqs=4,
        enable_prefix_caching=False,
        trust_remote_code=True,
        additional_config={"logical_nc_config": 2},
    )
    vc = ea.create_engine_config()
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    w = NeuronWorker(
        vllm_config=vc,
        local_rank=rank,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{dist_port}",
        is_driver_worker=rank == 0,
    )
    with set_current_vllm_config(vc):
        w.init_device()
    return w, vc


class _Acceptor(threading.Thread):
    """Rank 0: accepts (re)connections from the thinker; the newest one wins."""

    def __init__(self, address):
        super().__init__(daemon=True)
        self.listener = Listener(address, authkey=AUTHKEY)
        self.lock = threading.Lock()
        self.pending = None

    def run(self):
        while True:
            c = self.listener.accept()
            with self.lock:
                self.pending = c

    def take(self):
        with self.lock:
            c, self.pending = self.pending, None
        return c


def _rank_main(args, rank: int, world: int, dist_port: int) -> None:
    os.environ["NEURON_VISIBLE_DEVICES"] = args.devices
    os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
    os.environ.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    w, vc = _init_worker(args, rank, world, dist_port)
    from qwen3_omni_neuron.speech import Qwen3OmniSpeechRuntime, SpeechSampling, SpeechStreamer
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import get_tp_group

    with set_current_vllm_config(vc):
        _serve(args, w, get_tp_group(), Qwen3OmniSpeechRuntime, SpeechSampling, SpeechStreamer)


def _serve(args, w, tp, Runtime, Sampling, Streamer) -> None:
    import torch.distributed as dist

    cfg = _speech_section(args.deploy_config)
    kw = {k: cfg[k] for k in ("talker_s_max", "max_sessions", "pool_tokens") if k in cfg}
    if "ctx_buckets" in cfg:
        kw["ctx_buckets"] = tuple(int(c) for c in cfg["ctx_buckets"])
    if "batch_buckets" in cfg:
        kw["batch_buckets"] = tuple(int(b) for b in cfg["batch_buckets"])
    if "talker_kv_fp8" in cfg:  # talker KV pool dtype (default e4m3)
        kw["kv_fp8"] = bool(cfg["talker_kv_fp8"])
    from qwen3_omni_neuron.serving import _log_hbm

    _log_hbm("before the speech runtime")
    rt = Runtime(args.model, w.device, **kw)
    _log_hbm("after the speech runtime")
    H_thinker = rt.cfg.thinker_config.text_config.hidden_size
    stage = torch.zeros(STAGE_ROWS + 1, H_thinker, dtype=torch.bfloat16)
    rt.aux_buf = stage.to(w.device)
    rank0 = rt.rank == 0
    eos = int(getattr(rt.cfg, "im_end_token_id", 151645))
    st = Streamer(rt, eos)
    frames_per_iter = int(cfg.get("server_frames_per_iter", args.frames_per_iter))

    # ---- warm every graph, then one session end to end
    t0 = time.time()
    rt.warmup()
    for nb in rt.PROJ_BUCKETS:
        rt._mm_projection([0] * nb)
    cpu = tp.cpu_group
    dist.all_reduce(torch.zeros(1), group=cpu)
    c = rt.cfg
    prompt = [c.im_start_token_id, c.user_token_id, 198, 9707, c.im_end_token_id, 198]
    prompt += [c.im_start_token_id, c.assistant_token_id, 198]
    s = st.add("__warmup__", prompt, 9707, max_frames=st.FIRST_CHUNK + st.CHUNK + 2)
    s.output_ids += [9707] * (st.FIRST_CHUNK + st.CHUNK + 2)
    s.thinker_done = True
    while not s.done:
        st.run(8)
        if rank0:
            st.pop_audio("__warmup__")
    if rank0:
        st.pop_audio("__warmup__", force=True)
    st.drop("__warmup__")
    dist.all_reduce(torch.zeros(1), group=cpu)
    logger.info("speech server rank %d warm in %.1fs", rt.rank, time.time() - t0)
    _log_hbm("after the speech warmup")

    acc = conn = None
    if rank0:
        acc = _Acceptor(("127.0.0.1", args.port))
        acc.start()
        logger.info("speech server listening on 127.0.0.1:%d", args.port)
    stats = {"t0": time.time(), "iters": 0, "frames": 0, "busy": 0.0}
    ph = {"bcast": 0.0, "apply": 0.0, "run": 0.0, "audio": 0.0, "frame": 0.0, "tproj": 0.0}

    def _timed(fn, key):
        def w(*a, **k):
            t = time.time()
            r = fn(*a, **k)
            ph[key] += time.time() - t
            return r

        return w

    rt.frame_step = _timed(rt.frame_step, "frame")
    c2w_calls = {}  # n frames -> [calls, seconds]
    _dc = rt._decode_chunk

    def _decode_timed(codes, ctx):
        t = time.time()
        r = _dc(codes, ctx)
        e = c2w_calls.setdefault(int(codes.shape[1]), [0, 0.0])
        e[0] += 1
        e[1] += time.time() - t
        return r

    rt._decode_chunk = _decode_timed
    rt._text_projection = _timed(rt._text_projection, "tproj")
    _tp = rt.talker_prefill

    def _prefill_timed(rows_in, blocks, row, pos3=None):
        t = time.time()
        _tp(rows_in, blocks, row, pos3)
        if rank0:
            logger.debug(
                "talker prefill %d rows: %.0f ms", rows_in.shape[0], 1000 * (time.time() - t)
            )

    rt.talker_prefill = _prefill_timed

    def _stage(mm_pos, rows_b):
        """Stage a message's multimodal rows -> prompt positions -> staging rows (or None)."""
        if not mm_pos:
            return None
        n = len(mm_pos)
        assert n <= STAGE_ROWS, f"{n} multimodal rows > {STAGE_ROWS}"
        # Copy only the rows this message uses into the device buffer: the whole buffer is
        # STAGE_ROWS rows (134 MB at 32k), ~10 ms per host->device copy on every rank.
        # Rounding n up to a power of two keeps the number of copy shapes small.
        nb = min(STAGE_ROWS, max(256, 1 << (n - 1).bit_length()))
        stage[:n] = _from_bf16(rows_b, n, H_thinker)
        rt.aux_buf[:nb].copy_(stage[:nb].to(w.device))  # only rows < n are read; the last stays 0
        idx = {p: i for i, p in enumerate(mm_pos)}
        return lambda pos: [idx[p] for p in pos]

    while True:
        # 1) rank 0 collects the thinker's messages; every rank applies the same list
        msgs = []
        if rank0:
            nc = acc.take()
            if nc is not None:
                if conn is not None:
                    conn.close()
                conn = nc
                msgs.append(("reset",))
                conn.send(("ready",))
            busy = any(x.active and not x.done for x in st.sessions.values()) or bool(st.queue)
            if conn is not None:
                try:
                    timeout = 0.0 if busy else 0.005
                    while conn.poll(timeout):
                        msgs.extend(conn.recv())
                        timeout = 0.0
                except (EOFError, OSError):
                    conn = None
                    msgs.append(("reset",))
            elif not busy:
                time.sleep(0.005)
        ta = time.time()
        msgs = tp.broadcast_object(msgs, src=0)
        tb = time.time()
        ph["bcast"] += tb - ta
        for m in msgs:
            kind = m[0]
            if kind == "reset":
                for rid in list(st.sessions):
                    st.drop(rid)
            elif kind == "add":
                _, rid, prompt_ids, first, speaker, max_frames, smp, mm_pos, rows_b, grids = m
                cap = _stage(mm_pos, rows_b)
                try:
                    st.add(
                        rid,
                        prompt_ids,
                        first,
                        speaker=speaker,
                        max_frames=max_frames,
                        sampling=Sampling(**smp),
                        capture_rows=cap,
                        mm_grids=grids,
                    )
                except Exception:  # noqa: BLE001 - one bad request must not stop the server
                    logger.exception("speech session %s failed to start", rid)
                    if rank0 and conn is not None:
                        conn.send([("done", rid)])
            elif kind == "begin":
                _, rid, prompt_ids, speaker, max_frames, smp, grids = m
                try:
                    st.begin(
                        rid,
                        prompt_ids,
                        speaker=speaker,
                        max_frames=max_frames,
                        sampling=Sampling(**smp),
                        mm_grids=grids,
                    )
                except Exception:  # noqa: BLE001 - one bad request must not stop the server
                    logger.exception("speech session %s failed to start", rid)
                    st.drop(rid)
                    if rank0 and conn is not None:
                        conn.send([("done", rid)])
            elif kind in ("part", "final"):
                _, rid, arg, mm_pos, rows_b = m
                cap = _stage(mm_pos, rows_b)
                mm = (lambda pos, cap=cap: rt._mm_projection(cap(pos))) if cap else None
                try:
                    if kind == "part":
                        st.part(rid, arg, mm)
                    else:
                        st.final(rid, arg, mm)
                except Exception:  # noqa: BLE001
                    logger.exception("speech session %s failed in its prefill", rid)
                    st.drop(rid)
                    if rank0 and conn is not None:
                        conn.send([("done", rid)])
            elif kind == "tok":
                s = st.sessions.get(m[1])
                if s is not None:
                    s.output_ids.extend(m[2])
            elif kind == "fin":
                s = st.sessions.get(m[1])
                if s is not None:
                    s.thinker_done = True
            elif kind == "drop":
                st.drop(m[1])
        # 2) frames for every session with its next text row
        t1 = time.time()
        ph["apply"] += t1 - tb
        ran = st.run(frames_per_iter)
        t2 = time.time()
        if rank0 and st.queue and t2 - stats.get("qlog", 0.0) > 1.0:
            stats["qlog"] = t2
            logger.debug(
                "speech queue %d waiting (free rows %d, free talker tokens %d, active %d)",
                len(st.queue),
                len(rt.free_rows),
                rt.pool.available(),
                sum(1 for x in st.sessions.values() if x.active),
            )
        ph["run"] += t2 - t1
        # 3) audio chunks (rank 0 decodes) and completion, identical on every rank
        out = []
        for rid, s in list(st.sessions.items()):
            fin = s.done and s.thinker_done
            if rank0:
                first = s.audio_frames == 0
                wav = st.pop_audio(rid, force=fin)
                if wav is not None and wav.size:
                    out.append(("audio", rid, wav.astype(np.float32).tobytes()))
                    if first:
                        logger.debug(
                            "first audio %s: %.0f ms after add (first frame at %.0f ms)",
                            rid[-8:],
                            1000 * (time.time() - s.t_add),
                            1000 * ((s.t_first_frame or time.time()) - s.t_add),
                        )
            if fin:
                out.append(("done", rid))
                st.drop(rid)
        if rank0 and out and conn is not None:
            try:
                conn.send(out)
            except (EOFError, OSError):
                conn = None
        ph["audio"] += time.time() - t2
        stats["iters"] += 1
        stats["frames"] += ran
        stats["busy"] += time.time() - t1 if ran else 0.0
        if rank0 and time.time() - stats["t0"] > 20 and stats["frames"]:
            dt = time.time() - stats["t0"]
            fr = stats["frames"]
            logger.debug(
                "speech server %.0fs: %d frame steps (%.1f ms each incl. code2wav), busy %.0f%%, "
                "sessions %d | per frame step ms: bcast %.2f apply %.2f run %.2f (graph %.2f, "
                "text proj %.2f) audio %.2f",
                dt,
                fr,
                1000 * stats["busy"] / fr,
                100 * stats["busy"] / dt,
                len(st.sessions),
                *(1000 * ph[k] / fr for k in ("bcast", "apply", "run", "frame", "tproj", "audio")),
            )
            stats.update(t0=time.time(), iters=0, frames=0, busy=0.0)
            ph.update({k: 0.0 for k in ph})
            logger.debug(
                "code2wav calls (frames: n x ms): %s",
                ", ".join(
                    f"{k}: {v[0]} x {1000 * v[1] / v[0]:.1f}" for k, v in sorted(c2w_calls.items())
                ),
            )
            c2w_calls.clear()


def main(argv=None) -> None:
    import multiprocessing as mp

    p = argparse.ArgumentParser(description="Qwen3-Omni speech server (talker + code2wav)")
    p.add_argument("--model", required=True)
    p.add_argument("--devices", default="4,5,6,7", help="logical NeuronCores, one per rank")
    p.add_argument("--port", type=int, default=29655)
    p.add_argument("--dist-port", type=int, default=29656)
    p.add_argument("--deploy-config", default=None, help="reads stages[].qwen3_omni_speech")
    p.add_argument("--frames-per-iter", type=int, default=2)
    args = p.parse_args(argv)
    devs = [d for d in args.devices.split(",") if d.strip()]
    args.devices = ",".join(devs)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_rank_main, args=(args, r, len(devs), args.dist_port), daemon=False)
        for r in range(len(devs))
    ]
    for pr in procs:
        pr.start()
    try:
        while all(pr.is_alive() for pr in procs):
            time.sleep(1)
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
    raise SystemExit(1)


if __name__ == "__main__":
    main()
