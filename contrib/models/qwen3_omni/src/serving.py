# SPDX-License-Identifier: Apache-2.0
"""Serving glue for Qwen3-Omni speech output on Neuron: worker + scheduler.

The thinker runs as a normal vLLM request. The talker, code predictor and
code2wav run inside the same worker processes (see ``speech.py``), advanced a
few frames per engine step, right after the thinker's forward:

* ``Qwen3OmniSpeechWorker`` (one per rank) opens a ``SpeechSession`` on the
  step a request's prefill finishes (the multimodal rows are read from the
  thinker capture buffer then), feeds each new thinker token to it, runs
  talker frames, and returns new audio chunks (rank 0) in
  ``Qwen3OmniSpeechRunnerOutput``.
* ``Qwen3OmniSpeechScheduler`` keeps a request alive after the thinker stops
  (the talker needs about one frame per text token and then keeps going
  until codec EOS), so the engine keeps stepping, attaches the audio chunks
  to the request's outputs as ``multimodal_output = {"audio", "sr"}`` and
  only then reports the finish.

Every rank sees the same scheduler output and runs the same frames in the
same order relative to the thinker's collectives (the talker's EP all-reduce
spans all ranks), so this must run synchronously on each worker's main
thread: use ``async_scheduling=False``.

Per-request options travel in ``SamplingParams.extra_args``:
``{"speech": bool, "speaker": str, "max_audio_frames": int}``. Speech is on by
default when the engine is built with ``additional_config["qwen3_omni_speech"]``
(``{"enable": true, "default_speaker": ..., "frames_per_step": ...}``).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch
from vllm.v1.outputs import ModelRunnerOutput

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
# Q3O_STEP_TIMING=1: rank 0 logs the wall time of every engine step that runs a prefill or an
# encoder (debug; the step's device work is complete when its sampled tokens come back).
_STEP_TIMING = os.environ.get("Q3O_STEP_TIMING", "0") == "1"


def _step_meta(so) -> dict:
    n = so.num_scheduled_tokens
    pre = [r for r, k in n.items() if k > 1]
    enc = {r: list(v) for r, v in (getattr(so, "scheduled_encoder_inputs", None) or {}).items()}
    return {
        "prefill_tokens": sum(n[r] for r in pre),
        "prefill_reqs": len(pre),
        "decode_reqs": len(n) - len(pre),
        "encoder_items": sum(len(v) for v in enc.values()),
    }


@dataclass
class Qwen3OmniSpeechRunnerOutput(ModelRunnerOutput):
    # req_id -> float32 waveform bytes (rank 0 only)
    speech_audio: dict[str, bytes] = field(default_factory=dict)
    # requests whose speech finished this step (all audio flushed)
    speech_done: list[str] = field(default_factory=list)


def _sampling_for(req_id: str, sp, xa: dict, cfg: dict):
    """Per-request talker sampling. HF defaults; overridable from the deploy cfg or extra_args.

    The seed must be the same on every rank: the request seed when given, else a
    hash of the request id (identical on all ranks, unlike a random draw).
    """
    from qwen3_omni_neuron.speech import SpeechSampling

    d = {**dict(cfg.get("talker_sampling", {}) or {}), **dict(xa.get("talker_sampling", {}) or {})}
    seed = d.pop("seed", None)
    if seed is None:
        seed = getattr(sp, "seed", None)
    if seed is None:
        seed = zlib.crc32(req_id.encode())
    return SpeechSampling(**d, seed=int(seed))


def _speech_cfg(vllm_config) -> dict:
    ac = getattr(vllm_config, "additional_config", None) or {}
    return dict(ac.get("qwen3_omni_speech", {}) or {})


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _base_worker():
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    return NeuronWorker


def _log_hbm(when: str) -> None:
    """Log this logical core's HBM use (sizes the talker pool next to the thinker)."""
    try:
        used, free = torch.classes.neuron.Runtime().get_vnc_memory_stats()
    except Exception:  # noqa: BLE001 - CPU / no runtime
        return
    logger.info("Qwen3-Omni HBM %s: %.2f GiB used, %.2f GiB free", when, used / 2**30, free / 2**30)


def _mm_grids(new_req):
    """Image / video grids of a newly scheduled request for the talker's 3D M-RoPE (read
    now: the runner drops the multimodal item data once the encoder outputs are cached)."""
    from qwen3_omni_neuron.speech import mm_grids_from_features

    return mm_grids_from_features(getattr(new_req, "mm_features", None))


class Qwen3OmniSpeechWorker(_base_worker()):
    """NeuronWorker that advances the speech sessions every engine step."""

    def _speech(self):
        st = getattr(self, "_q3o_streamer", None)
        if st is None:
            from qwen3_omni_neuron.speech import (
                Qwen3OmniSpeechRuntime,
                SpeechStreamer,
                _thinker_capture_buffer,
            )

            cfg = _speech_cfg(self.vllm_config)
            rt = getattr(self, "_qwen3_omni_speech", None)
            if rt is None:
                kw = {
                    k: cfg[k] for k in ("talker_s_max", "max_sessions", "pool_tokens") if k in cfg
                }
                if "ctx_buckets" in cfg:
                    kw["ctx_buckets"] = tuple(int(c) for c in cfg["ctx_buckets"])
                if "batch_buckets" in cfg:
                    kw["batch_buckets"] = tuple(int(b) for b in cfg["batch_buckets"])
                if "talker_kv_fp8" in cfg:  # talker KV pool dtype (default e4m3)
                    kw["kv_fp8"] = bool(cfg["talker_kv_fp8"])
                _log_hbm("before the speech runtime")
                rt = Qwen3OmniSpeechRuntime(self.model_config.model, self.device, **kw)
                self._qwen3_omni_speech = rt
            if rt.aux_buf is None:
                rt.aux_buf = _thinker_capture_buffer(self)
                _log_hbm("after the speech runtime and the capture buffer")
            st = SpeechStreamer(rt, int(getattr(rt.cfg, "im_end_token_id", 151645)))
            st.cfg = cfg
            st.pending = {}  # req_id -> (prompt_ids, speaker, max_frames) until the first token
            st.thinker_live = set()
            st.sampled_thinker = set()  # requests whose thinker samples (temperature > 0)
            self._q3o_streamer = st
        return st

    def _speech_enabled(self) -> bool:
        return bool(_speech_cfg(self.vllm_config).get("enable", False))

    # -- second encoder: the audio tower ------------------------------------------
    #
    # The vLLM Neuron runner compiles, traces and warms ONE encoder (``get_encoder()``,
    # ``encoder_neuron_config``): the vision tower. The audio tower gets the same treatment
    # here, from ``additional_config.audio_encoder_neuron_config``.

    def _audio_tower_model(self):
        """The thinker when it has both towers (audio is then the second encoder), else None."""
        m = self._unwrap_encoder_model()
        if m is None or getattr(m, "visual", None) is None:
            return None
        return m if getattr(m, "audio_tower", None) is not None else None

    def _audio_nc(self):
        from qwen3_omni_neuron.config import audio_encoder_neuron_config

        nc = audio_encoder_neuron_config(self.vllm_config)
        vnc = self.model_runner.encoder_neuron_config
        if (
            nc is not None
            and vnc is not None
            and (nc.tp_size, nc.dp_size) != (vnc.tp_size, vnc.dp_size)
        ):
            raise ValueError(
                "Qwen3-Omni: the audio and vision encoders share the encoder TP/DP groups; "
                f"audio tp/dp {(nc.tp_size, nc.dp_size)} != vision {(vnc.tp_size, vnc.dp_size)}"
            )
        return nc

    def load_model(self) -> None:
        super().load_model()
        m = self._audio_tower_model()
        runner = self.model_runner
        if m is None or getattr(runner, "_compiled_encoder_attr", None) is None:
            return  # no second tower, or eager/CPU mode (the runner compiled nothing)
        m.audio_tower = runner._compile_model(m.audio_tower)
        redecorate = runner.redecorate_compiled_model

        def redecorate_with_audio():
            redecorate()
            tower = m.audio_tower
            m.audio_tower = runner._compile_model(getattr(tower, "_orig_mod", tower))

        runner.redecorate_compiled_model = redecorate_with_audio
        logger.info("Qwen3-Omni: audio tower compiled as the second encoder")

    def _audio_jobs(self, device):
        m = self._audio_tower_model()
        nc = self._audio_nc() if m is not None else None
        if nc is None or not nc.num_encoder_input_buckets:
            return m, nc, []
        cache = self.model_runner.encoder_cache
        shapes = sorted(
            nc.get_encoder_graph_shapes(),
            key=lambda sh: (sh.num_blocks * sh.block_size, sh.bucket),
            reverse=True,
        )
        out = []
        for block_size, bucket, _ in shapes:
            with self._encoder_grad_context():
                kw = m.build_audio_synthetic_inputs(bucket, nc.for_block_size(block_size), device)
                kw["encoder_cache_buffer"] = cache.buffer
            out.append((block_size, bucket, kw))
        return m, nc, out

    def _build_encoder_trace_jobs(self, *, native_compile_only: bool = False):
        jobs = super()._build_encoder_trace_jobs(native_compile_only=native_compile_only)
        if self._audio_tower_model() is None:
            return jobs
        if not native_compile_only:
            logger.warning("Qwen3-Omni: audio tower trace jobs need the native compile route")
            return jobs
        m, _, audio = self._audio_jobs(self.model_runner.device)
        args = self.model_runner.resolve_graph_compiler_args("encoder")
        jobs += [(self._encoder_job_callable(m.audio_tower), kw, args) for _, _, kw in audio]
        return jobs

    def _warmup_encoder(self) -> None:
        super()._warmup_encoder()
        m = self._audio_tower_model()
        if m is None:
            return
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        device = next(m.audio_tower.parameters()).device
        _, _, audio = self._audio_jobs(device)
        args = self.model_runner.resolve_graph_compiler_args("encoder")
        for i, (block_size, bucket, kw) in enumerate(audio):
            logger.info(
                "  Audio encoder warmup [%d/%d]: bucket=%d blocks, block_size=%d",
                i + 1,
                len(audio),
                bucket,
                block_size,
            )
            with self._encoder_grad_context(), scoped_compiler_args(args):
                m.audio_tower(**kw)
        logger.info("Audio encoder warmup complete")

    def compile_or_warm_up_model(self):
        times = super().compile_or_warm_up_model()
        if self._speech_enabled():
            if self._speech_remote_addr():
                r = self._remote()
                if r:
                    from qwen3_omni_neuron.speech import _thinker_capture_buffer

                    r.buf = _thinker_capture_buffer(self)
                    r.warmup(r.buf)
                    r.connect()  # waits until the speech server's graphs are warm
            else:
                self._speech_warmup()
        return times

    # -- split deployment: speech on other cores, behind qwen3_omni_speech.remote
    def _speech_remote_addr(self):
        return _speech_cfg(self.vllm_config).get("remote")

    def _remote(self):
        """Thinker rank 0's RemoteSpeechClient; False on the other ranks."""
        r = getattr(self, "_q3o_remote", None)
        if r is None:
            r = False
            if self.rank == 0:
                from qwen3_omni_neuron.speech_remote import RemoteSpeechClient

                r = RemoteSpeechClient(self._speech_remote_addr(), self.device)
                r.cfg = _speech_cfg(self.vllm_config)
                r.pending, r.sessions, r.buf, r.t_add = {}, set(), None, {}
                # incremental talker prefill: rid -> prompt positions already sent (begun
                # sessions) and the positions the thinker has run after this step
                r.sent, r.upto = {}, {}
                tc = self.model_config.hf_config.thinker_config
                r.mm_ids = {tc.audio_token_id, tc.image_token_id, tc.video_token_id}
            self._q3o_remote = r
        return r

    def _remote_execute(self, scheduler_output):
        r = self._remote()
        if r:
            cfg = r.cfg
            for q in scheduler_output.scheduled_new_reqs:
                sp = q.sampling_params
                xa = (getattr(sp, "extra_args", None) or {}) if sp else {}
                if xa.get("speech", True):
                    r.pending[q.req_id] = entry = (
                        list(q.prompt_token_ids or []),
                        str(xa.get("speaker", cfg.get("default_speaker", "ethan"))),
                        int(xa.get("max_audio_frames", cfg.get("max_audio_frames", 4096))),
                        dataclasses.asdict(_sampling_for(q.req_id, sp, xa, cfg)),
                        _mm_grids(q),
                    )
                    # the talker prefill follows the thinker's prefill chunks
                    prompt, spk, mf, smp, grids = entry
                    r.begin(q.req_id, prompt, spk, mf, smp, grids)
                    r.sent[q.req_id] = 0
            self._track_prefill(r, scheduler_output)
            for rid in scheduler_output.finished_req_ids:
                r.pending.pop(rid, None)
                if rid in r.sessions:
                    r.finish(rid)
                elif r.sent.pop(rid, None) is not None:  # finished before its first token
                    r.drop(rid)
                r.upto.pop(rid, None)
            for rid in getattr(scheduler_output, "speech_abort_ids", ()) or ():
                r.pending.pop(rid, None)
                if rid in r.sessions:
                    r.sessions.discard(rid)
                    r.drop(rid)
                elif r.sent.pop(rid, None) is not None:
                    r.drop(rid)
                r.upto.pop(rid, None)
        out = super().execute_model(scheduler_output)
        if out is None:
            return None
        return self._remote_step(out)

    @staticmethod
    def _track_prefill(r, so) -> None:
        """Prompt positions each begun request has run once this step is done."""
        n = so.num_scheduled_tokens
        for q in so.scheduled_new_reqs:
            if q.req_id in r.sent:
                r.upto[q.req_id] = int(q.num_computed_tokens) + int(n.get(q.req_id, 0))
        c = so.scheduled_cached_reqs
        for rid, done in zip(
            getattr(c, "req_ids", ()) or (), getattr(c, "num_computed_tokens", ())
        ):
            if rid in r.sent:
                upto = int(done) + int(n.get(rid, 0))
                if upto < r.sent[rid]:  # preempted and recomputed: start the session again
                    r.drop(rid)
                    del r.sent[rid]
                    r.upto.pop(rid, None)
                    continue
                r.upto[rid] = upto

    def _send_rows(self, r, rid, prompt, upto):
        """Multimodal positions in [sent, upto) and their capture rows; marks them sent."""
        lo = r.sent[rid]
        mm_pos = [p for p in range(lo, min(upto, len(prompt))) if prompt[p] in r.mm_ids]
        rows = r.gather_rows(r.buf, self._capture_rows(rid)(mm_pos)) if mm_pos else None
        r.sent[rid] = max(lo, upto)
        return mm_pos, rows

    def _remote_step(self, out):
        r = self._remote()
        if not r or not (r.sessions or r.pending):
            return out
        if not isinstance(out, ModelRunnerOutput):
            raise RuntimeError("Qwen3-Omni speech serving needs async_scheduling=False")
        req_ids = out.req_ids or []
        sampled = out.sampled_token_ids
        for i, rid in enumerate(req_ids):
            toks = [int(t) for t in sampled[i]] if i < len(sampled) else []
            if not toks:
                if rid in r.pending and rid in r.sent and rid in r.upto:  # a prefill chunk ran
                    prompt = r.pending[rid][0]
                    if r.upto[rid] > r.sent[rid]:
                        mm_pos, rows = self._send_rows(r, rid, prompt, r.upto[rid])
                        r.part(rid, r.sent[rid], mm_pos, rows)
                continue
            if rid in r.sessions:
                r.tokens(rid, toks)
            elif rid in r.pending:
                prompt, spk, mf, smp, grids = r.pending.pop(rid)
                if rid in r.sent:
                    mm_pos, rows = self._send_rows(r, rid, prompt, len(prompt))
                    r.final(rid, toks[0], mm_pos, rows)
                    del r.sent[rid]
                    r.upto.pop(rid, None)
                else:
                    mm_pos = [p for p, t in enumerate(prompt) if t in r.mm_ids]
                    rows = r.gather_rows(r.buf, self._capture_rows(rid)(mm_pos)) if mm_pos else None
                    r.add(rid, prompt, toks[0], spk, mf, smp, mm_pos, rows, grids)
                r.t_add[rid] = time.time()
                if len(toks) > 1:
                    r.tokens(rid, toks[1:])
                r.sessions.add(rid)
        r.flush()
        # nothing for the thinker to do (only speech draining): wait briefly for audio
        idle = not any(sampled[i] for i in range(min(len(req_ids), len(sampled))))
        audio, done = r.receive(wait_s=0.005 if idle and r.sessions else 0.0)
        for rid in audio:
            t = r.t_add.pop(rid, None)
            if t is not None:
                logger.debug(
                    "thinker got first audio %s %.0f ms after add",
                    rid[-8:],
                    1000 * (time.time() - t),
                )
        for rid in done:
            r.sessions.discard(rid)
        if not audio and not done:
            return out
        base = {f.name: getattr(out, f.name) for f in dataclasses.fields(ModelRunnerOutput)}
        return Qwen3OmniSpeechRunnerOutput(**base, speech_audio=audio, speech_done=done)

    def _speech_warmup(self):
        """Compile every speech graph a request can hit, so serving never stalls on neuronx-cc."""
        import time

        t0 = time.time()
        st = self._speech()
        rt = st.rt
        c = rt.cfg
        nl = 198  # "\n"
        prompt = [
            c.im_start_token_id,
            c.user_token_id,
            nl,
            9707,
            c.im_end_token_id,
            nl,
            c.im_start_token_id,
            c.assistant_token_id,
            nl,
        ]
        rt.warmup()  # every graph shape (projections, code predictor, talker buckets, code2wav)
        # Rank 0 also compiles code2wav, so it can finish minutes after the others; the session
        # below all-reduces on device (30 s execution timeout): line the ranks up on the host first.
        if rt.world > 1:
            import torch
            import torch.distributed as dist
            from vllm.distributed.parallel_state import get_tp_group

            # host-side barrier: tiny all-reduce on the gloo CPU group (the device barrier
            # is not implemented for the Neuron PrivateUse1 backend)
            dist.all_reduce(torch.zeros(1), group=get_tp_group().cpu_group)
        # plus one real session end to end (the streaming path itself)
        s = st.add("__warmup__", prompt, 9707, max_frames=st.FIRST_CHUNK + st.CHUNK + 2)
        s.output_ids += [9707] * (st.FIRST_CHUNK + st.CHUNK + 2)
        s.thinker_done = True
        while not s.done:
            st.run(8)
            if rt.rank == 0:
                st.pop_audio("__warmup__")
        if rt.rank == 0:
            st.pop_audio("__warmup__", force=True)
        st.drop("__warmup__")
        logger.info("Qwen3-Omni speech warmup on rank %d: %.1fs", rt.rank, time.time() - t0)

    def execute_model(self, scheduler_output):
        if _STEP_TIMING:
            self._step_t0 = time.perf_counter()
            self._step_meta = _step_meta(scheduler_output)
        if not self._speech_enabled():
            out = super().execute_model(scheduler_output)
            if out is not None:
                self._log_step()
            return out
        if self._speech_remote_addr():
            return self._remote_execute(scheduler_output)
        st = self._speech()
        cfg = st.cfg
        for r in scheduler_output.scheduled_new_reqs:
            xa = (getattr(r.sampling_params, "extra_args", None) or {}) if r.sampling_params else {}
            if r.sampling_params is not None and (r.sampling_params.temperature or 0) > 0:
                st.sampled_thinker.add(r.req_id)
            if xa.get("speech", True):
                st.pending[r.req_id] = (
                    list(r.prompt_token_ids or []),
                    str(xa.get("speaker", cfg.get("default_speaker", "ethan"))),
                    int(xa.get("max_audio_frames", cfg.get("max_audio_frames", 4096))),
                    _sampling_for(r.req_id, r.sampling_params, xa, cfg),
                    _mm_grids(r),
                )
        for rid in scheduler_output.finished_req_ids:
            st.pending.pop(rid, None)
            st.sampled_thinker.discard(rid)
            s = st.sessions.get(rid)
            if s is not None:
                s.thinker_done = True
        for rid in getattr(scheduler_output, "speech_abort_ids", ()) or ():
            st.pending.pop(rid, None)
            st.drop(rid)
        st.thinker_live = set(scheduler_output.num_scheduled_tokens)
        out = super().execute_model(scheduler_output)
        if out is None:
            return None  # sample_tokens follows
        return self._speech_step(out)

    def _log_step(self):
        meta = getattr(self, "_step_meta", None)
        if meta is None or self.rank != 0:
            return
        self._step_meta = None
        dt = (time.perf_counter() - self._step_t0) * 1e3
        if meta["prefill_tokens"] or meta["encoder_items"]:
            logger.info(
                "[step] %.1f ms: %d prefill tokens (%d reqs), %d decode reqs, encoder %s",
                dt,
                meta["prefill_tokens"],
                meta["prefill_reqs"],
                meta["decode_reqs"],
                meta["encoder_items"],
            )

    def sample_tokens(self, grammar_output):
        out = super().sample_tokens(grammar_output)
        if _STEP_TIMING:
            self._log_step()
        if not self._speech_enabled():
            return out
        return self._remote_step(out) if self._speech_remote_addr() else self._speech_step(out)

    def _speech_stats(self, t_talker, frames, live):
        """Rank 0: every ~20 s log the engine-step split between thinker and talker."""
        import time as _time

        st = self._q3o_streamer
        a = getattr(self, "_q3o_acc", None)
        now = _time.time()
        if a is None:
            a = self._q3o_acc = {
                "t0": now,
                "steps": 0,
                "talker": 0.0,
                "frames": 0,
                "live": 0,
                "last": now,
            }
        a["steps"] += 1
        a["talker"] += t_talker
        a["frames"] += frames
        a["live"] += live
        if now - a["t0"] >= 20 and st.rt.rank == 0:
            dt = now - a["t0"]
            logger.info(
                "speech stats %.0fs: %d steps (%.1f ms/step), talker %.0f%% of wall, %d frame steps "
                "(%.1f ms each), mean live sessions %.2f",
                dt,
                a["steps"],
                1000 * dt / a["steps"],
                100 * a["talker"] / dt,
                a["frames"],
                1000 * a["talker"] / max(1, a["frames"]),
                a["live"] / a["steps"],
            )
            self._q3o_acc = None

    def _capture_rows(self, rid):
        """Prompt positions -> the request's thinker KV slots (= capture-buffer rows)."""
        req = self.model_runner.requests[rid]
        blocks = list(req.block_ids[0])
        bs = int(self.cache_config.block_size)

        def rows(positions):
            return [blocks[p // bs] * bs + p % bs for p in positions]

        return rows

    def _speech_step(self, out):
        st = self._speech()
        if not st.sessions and not st.pending:
            return out
        if not isinstance(out, ModelRunnerOutput):
            raise RuntimeError("Qwen3-Omni speech serving needs async_scheduling=False")
        # 1) feed the thinker tokens sampled this step. A sampling thinker need not draw
        # the same token on every rank, and the talker inputs must agree: use rank 0's.
        req_ids = out.req_ids or []
        sampled = out.sampled_token_ids
        if st.sampled_thinker.intersection(req_ids):
            from vllm.distributed.parallel_state import get_tp_group

            sampled = get_tp_group().broadcast_object([list(map(int, t)) for t in sampled], src=0)
        for i, rid in enumerate(req_ids):
            toks = sampled[i] if i < len(sampled) else []
            if not toks:
                continue
            s = st.sessions.get(rid)
            if s is not None:
                s.output_ids.extend(int(t) for t in toks)
            elif rid in st.pending:
                prompt, spk, mf, smp, grids = st.pending.pop(rid)
                s = st.add(
                    rid,
                    prompt,
                    int(toks[0]),
                    speaker=spk,
                    max_frames=mf,
                    sampling=smp,
                    capture_rows=self._capture_rows(rid),
                    mm_grids=grids,
                )
                s.output_ids.extend(int(t) for t in toks[1:])
        # 2) run talker frames. While any thinker is still decoding, only top up sessions whose
        # audio is < lead_s ahead of real-time playback (or has not started), a few frames per
        # step, so the text keeps streaming; once every thinker is done, run ahead freely.
        # Every rank must run the same number of frames (the talker all-reduces): rank 0 decides.
        cfg = st.cfg
        import time as _time

        n = int(cfg.get("frames_per_step", 8))
        if st.thinker_live:
            now, lead = _time.time(), float(cfg.get("lead_s", 2.0))
            fd = st.rt.FRAME_S
            hungry = any(
                x.active
                and not x.done
                and (x.t_first_frame is None or len(x.frames) * fd - (now - x.t_first_frame) < lead)
                for x in st.sessions.values()
            ) or bool(st.queue)
            n = int(cfg.get("frames_per_step_busy", 2)) if hungry else 0
            if st.rt.world > 1:
                from vllm.distributed.parallel_state import get_tp_group

                n = int(get_tp_group().broadcast_object(n, src=0))
        t0 = _time.time()
        ran = st.run(n)
        self._speech_stats(
            _time.time() - t0, ran, len([x for x in st.sessions.values() if x.active])
        )
        # 3) audio chunks (rank 0 decodes), and completion
        audio, done = {}, []
        rank0 = st.rt.rank == 0
        for rid, s in list(st.sessions.items()):
            fin = s.done and s.thinker_done
            if rank0:
                w = st.pop_audio(rid, force=fin)
                if w is not None and w.size:
                    audio[rid] = w.astype(np.float32).tobytes()
            if fin:
                done.append(rid)
                st.drop(rid)
        if not audio and not done:
            return out
        base = {f.name: getattr(out, f.name) for f in dataclasses.fields(ModelRunnerOutput)}
        return Qwen3OmniSpeechRunnerOutput(**base, speech_audio=audio, speech_done=done)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def _base_scheduler():
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    return NeuronScheduler


class Qwen3OmniSpeechScheduler(_base_scheduler()):
    """Keeps speech requests alive after the thinker finishes, until the talker is done."""

    def __init__(self, *args, **kwargs):
        from qwen3_omni_neuron.config import pinned_vllm_config

        # the base constructor caps the encoder tokens of a step (audio + vision budgets)
        with pinned_vllm_config(kwargs.get("vllm_config", args[0] if args else None)):
            super().__init__(*args, **kwargs)
        self._speech_enabled = bool(_speech_cfg(self.vllm_config).get("enable", False))
        self._speech_reqs: set[str] = set()  # thinker running, speech on
        # req_id -> [client_index, finish_reason, stop_reason]
        self._draining: dict[str, list] = {}
        self._speech_abort: set[str] = set()
        # The talker's first two frames need the thinker's 2nd and 3rd tokens. The Neuron
        # scheduler runs a waiting prefill before any decode, so under a burst of arrivals a
        # request that just got its first token waits for every queued prefill (~0.3 s each)
        # before it can speak. Hold the waiting queue for up to ``first_audio_hold`` decode
        # steps while a speech request still needs those tokens.
        cfg = _speech_cfg(self.vllm_config)
        self._first_audio_tokens = int(cfg.get("first_audio_tokens", 3))
        self._first_audio_hold = int(cfg.get("first_audio_hold", 3))
        self._held = 0

    # -- request bookkeeping
    def add_request(self, request) -> None:
        sp = request.sampling_params
        xa = (getattr(sp, "extra_args", None) or {}) if sp is not None else {}
        if xa.get("speech", self._speech_enabled):
            self._speech_reqs.add(request.request_id)
        super().add_request(request)

    def finish_requests(self, request_ids, finished_status):
        ids = (
            [request_ids]
            if isinstance(request_ids, str)
            else (
                list(self.requests) + list(self._draining)
                if request_ids is None
                else list(request_ids)
            )
        )
        for rid in ids:
            if rid in self._draining:
                del self._draining[rid]
                self._speech_abort.add(rid)
            elif rid in self._speech_reqs:
                self._speech_reqs.discard(rid)
                self._speech_abort.add(rid)
        return super().finish_requests(request_ids, finished_status)

    def has_requests(self) -> bool:
        return bool(self._draining) or super().has_requests()

    def has_unfinished_requests(self) -> bool:
        return bool(self._draining) or super().has_unfinished_requests()

    def get_num_unfinished_requests(self) -> int:
        return super().get_num_unfinished_requests() + len(self._draining)

    def _hold_prefills(self) -> bool:
        if not self._speech_enabled or not self.waiting or self._held >= self._first_audio_hold:
            return False
        return any(
            r.request_id in self._speech_reqs
            and r.num_output_tokens < self._first_audio_tokens
            and r.num_output_tokens > 0
            for r in self.running
        )

    def schedule(self, *args, **kwargs):
        if self._hold_prefills():
            self._held += 1
            held = list(self.waiting)
            self.waiting.clear()
            try:
                so = super().schedule(*args, **kwargs)
            finally:
                self.waiting.extendleft(reversed(held))
        else:
            self._held = 0
            so = super().schedule(*args, **kwargs)
        so.speech_abort_ids = self._speech_abort
        self._speech_abort = set()
        return so

    # -- outputs
    def update_from_output(self, scheduler_output, model_runner_output):
        from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs

        result = super().update_from_output(scheduler_output, model_runner_output)
        audio = getattr(model_runner_output, "speech_audio", None) or {}
        done = set(getattr(model_runner_output, "speech_done", None) or ())

        def mm(rid):
            b = audio.pop(rid, None)
            if b is None:
                return None
            return {
                "audio": torch.from_numpy(np.frombuffer(b, np.float32).copy()),
                "sr": torch.tensor(SAMPLE_RATE),
            }

        out: dict[int, OmniEngineCoreOutputs] = {}
        for ci, eco in result.items():
            new_list = []
            for o in eco.outputs:
                rid = o.request_id
                fields = {f: getattr(o, f) for f in o.__struct_fields__}
                if rid in self._speech_reqs and o.finish_reason is not None:
                    self._speech_reqs.discard(rid)
                    if o.finish_reason.name in ("STOP", "LENGTH") and rid not in done:
                        self._draining[rid] = [ci, fields["finish_reason"], fields["stop_reason"]]
                        fields["finish_reason"], fields["stop_reason"] = None, None
                        eco.finished_requests = (eco.finished_requests or set()) - {rid} or None
                m = mm(rid)
                if m is not None:
                    fields["multimodal_output"] = m
                new_list.append(OmniEngineCoreOutput(**fields))
            ef = {f: getattr(eco, f) for f in eco.__struct_fields__ if f != "outputs"}
            out[ci] = OmniEngineCoreOutputs(**ef, outputs=new_list)
        # audio / completion for requests whose thinker already finished
        for rid in list(self._draining):
            m = mm(rid)
            fin = rid in done
            if m is None and not fin:
                continue
            ci, fr, sr = self._draining[rid]
            if fin:
                del self._draining[rid]
            o = OmniEngineCoreOutput(
                request_id=rid,
                new_token_ids=[],
                multimodal_output=m,
                finish_reason=fr if fin else None,
                stop_reason=sr if fin else None,
            )
            tgt = out.setdefault(ci, OmniEngineCoreOutputs(outputs=[]))
            tgt.outputs.append(o)
            if fin:
                tgt.finished_requests = (tgt.finished_requests or set()) | {rid}
        # audio for requests whose thinker is running but produced no token this step (e.g. a
        # step spent on another request's prefill): send it now instead of dropping it
        for rid in list(audio):
            req = self.requests.get(rid)
            if req is None:
                audio.pop(rid)  # aborted
                continue
            o = OmniEngineCoreOutput(request_id=rid, new_token_ids=[], multimodal_output=mm(rid))
            out.setdefault(req.client_index, OmniEngineCoreOutputs(outputs=[])).outputs.append(o)
        return out
