"""Closed-loop concurrency benchmark: one audio, video or image input per request, text output
(SPEECH=1: text + streamed speech).
usage: URL=... DATA=DIR python bench_audio.py OUT_DIR C:N [C:N ...]  (C concurrent clients, N measured requests)
DIR holds manifest.jsonl. Each entry has one of "wav" (16 kHz mono WAV, sent as base64 input_audio;
extract_audio.py), "video" (MP4 as a base64 data URL; ../video_thinker/prepare_videos.py) or "image",
and optionally "text" (put before the instruction; make_text_padded.py; an entry with only
"text" sends a text-only request). Env: MODEL, PROMPT,
MAX_TOKENS (600), IGNORE_EOS (1), AUDIO_IN_VIDEO (0; 1 sends mm_processor_kwargs use_audio_in_video),
SPEECH (0; 1 asks for "modalities": ["text", "audio"], voice Ethan, and adds TTFA (first audio
chunk), reply audio seconds, RTF = E2E / audio seconds and audio seconds generated per second).
Each level: 2*C warm-up requests (not counted), then N requests drawn in a fixed shuffled order
from manifest.jsonl. Per request: TTFT (first content chunk), TPOT = (t_last - t_first) / (out - 1),
E2E; prompt / completion tokens from the server's usage. Throughput = tokens / wall time of the
measured window (first send to last finish)."""

import base64
import json
import os
import random
import statistics as st
import sys
import threading
import time
import urllib.request

URL = os.environ.get("URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "600"))
IGNORE_EOS = os.environ.get("IGNORE_EOS", "1") == "1"
PROMPT = os.environ.get("PROMPT", "请详细描述这段音频的内容，包括说话内容、声音和环境。")
D = os.path.expanduser(os.environ.get("DATA", "~/audio_bench"))
clips = [json.loads(line) for line in open(f"{D}/manifest.jsonl")]
random.Random(0).shuffle(clips)
b64 = {}


AUDIO_IN_VIDEO = os.environ.get("AUDIO_IN_VIDEO", "0") == "1"
SPEECH = os.environ.get("SPEECH", "0") == "1"


def _b64(path):
    if path not in b64:
        with open(path, "rb") as f:
            b64[path] = base64.b64encode(f.read()).decode()
    return b64[path]


def audio(c):
    return _b64(f"{D}/wav/{c['wav']}")


def media(c):
    """The request's media part: a wav (input_audio), a video or an image (data URL).
    "wav" wins: audio manifests also record their source video."""
    if c.get("wav"):
        return {"type": "input_audio", "input_audio": {"data": audio(c), "format": "wav"}}
    if c.get("video"):
        url = f"data:video/mp4;base64,{_b64(os.path.join(D, c['video']))}"
        return {"type": "video_url", "video_url": {"url": url}}
    if c.get("image"):
        url = f"data:image/jpeg;base64,{_b64(os.path.join(D, c['image']))}"
        return {"type": "image_url", "image_url": {"url": url}}
    if c.get("text"):
        return None
    raise ValueError(f"manifest entry has no wav, video, image or text: {c}")


def one(c):
    body = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "modalities": ["text", "audio"] if SPEECH else ["text"],
        "messages": [
            {
                "role": "user",
                "content": [
                    m
                    for m in (
                        media(c),
                        {
                            "type": "text",
                            "text": c["text"] + "\n\n" + PROMPT if c.get("text") else PROMPT,
                        },
                    )
                    if m is not None
                ],
            }
        ],
    }
    if IGNORE_EOS:
        body["ignore_eos"] = True
    if SPEECH:
        body["audio"] = {"format": "pcm", "voice": "Ethan"}
    if AUDIO_IN_VIDEO and c.get("video") and not c.get("wav"):
        body["mm_processor_kwargs"] = {"use_audio_in_video": True}
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    t_first = t_last = t_audio = None
    pcm_bytes = 0
    usage = None
    nchunk = 0
    err = None
    text = ""
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    s = (ch.get("delta") or {}).get("content")
                    if s and d.get("modality") == "audio":  # base64 PCM16, 24 kHz
                        t_audio = t_audio or time.time()
                        pcm_bytes += len(base64.b64decode(s))
                    elif s:
                        now = time.time()
                        t_first = t_first or now
                        t_last = now
                        nchunk += 1
                        text += s
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    t1 = time.time()
    out = (usage or {}).get("completion_tokens") or nchunk
    audio_s = pcm_bytes / 2 / 24000
    return {
        "ttfa": None if t_audio is None else t_audio - t0,
        "audio_s": audio_s,
        "rtf": (t1 - t0) / audio_s if audio_s else None,
        "wav": c.get("wav") or c.get("video") or c.get("image") or "text",
        "seconds": c.get("seconds", 0.0),
        "t0": t0,
        "t1": t1,
        "err": err,
        "ttft": None if t_first is None else t_first - t0,
        "e2e": t1 - t0,
        "tpot": (t_last - t_first) / (out - 1) if t_first and out > 1 else None,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": out,
        "chunks": nchunk,
        "text": text[:200],
        "text_full": text,
    }


def level(C, N, start):
    seq = [clips[(start + i) % len(clips)] for i in range(N)]
    lock = threading.Lock()
    res = []
    it = iter(seq)

    def worker():
        while True:
            with lock:
                c = next(it, None)
            if c is None:
                return
            r = one(c)
            with lock:
                res.append(r)

    th = [threading.Thread(target=worker) for _ in range(C)]
    [t.start() for t in th]
    [t.join() for t in th]
    return res


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def stats(v):
    return (
        {"mean": st.mean(v), "p50": pct(v, 0.5), "p90": pct(v, 0.9), "p99": pct(v, 0.99)}
        if v
        else {}
    )


out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
pos = 0
for spec in sys.argv[2:]:
    C, N = (int(x) for x in spec.split(":"))
    level(C, 2 * C, pos)
    pos += 2 * C  # warm-up
    res = level(C, N, pos)
    pos += N
    ok = [r for r in res if not r["err"] and r["ttft"] is not None]
    wall = max(r["t1"] for r in res) - min(r["t0"] for r in res)
    tin = sum(r["prompt_tokens"] or 0 for r in ok)
    tout = sum(r["completion_tokens"] for r in ok)
    s = {
        "concurrency": C,
        "requests": N,
        "ok": len(ok),
        "errors": len(res) - len(ok),
        "wall_s": wall,
        "output_tok_s": tout / wall,
        "input_tok_s": tin / wall,
        "req_s": len(ok) / wall,
        "prompt_tokens": stats([r["prompt_tokens"] for r in ok if r["prompt_tokens"]]),
        "completion_tokens": stats([r["completion_tokens"] for r in ok]),
        "audio_seconds": stats([r["seconds"] for r in ok]),
        "ttft_ms": stats([1e3 * r["ttft"] for r in ok]),
        "tpot_ms": stats([1e3 * r["tpot"] for r in ok if r["tpot"]]),
        "e2e_s": stats([r["e2e"] for r in ok]),
    }
    if SPEECH:
        s.update(
            ttfa_ms=stats([1e3 * r["ttfa"] for r in ok if r["ttfa"] is not None]),
            reply_audio_s=stats([r["audio_s"] for r in ok]),
            rtf=stats([r["rtf"] for r in ok if r["rtf"]]),
            audio_s_per_s=sum(r["audio_s"] for r in ok) / wall,
            no_audio=sum(1 for r in ok if not r["audio_s"]),
        )
    with open(f"{out_dir}/c{C}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{out_dir}/c{C}.summary.json", "w") as f:
        json.dump(s, f, indent=1)
    print(
        f"SUMMARY C={C} n={len(ok)}/{N} err={s['errors']} wall {wall:.1f}s | out {s['output_tok_s']:.1f} tok/s "
        f"in {s['input_tok_s']:.1f} tok/s {s['req_s']:.2f} req/s | TTFT p50 {s['ttft_ms']['p50']:.0f} p90 {s['ttft_ms']['p90']:.0f} ms "
        f"| TPOT p50 {s['tpot_ms']['p50']:.1f} p90 {s['tpot_ms']['p90']:.1f} ms | prompt {s['prompt_tokens'].get('mean', 0):.0f} "
        f"out {s['completion_tokens']['mean']:.0f} tok"
        + (
            f" | TTFA p50 {s['ttfa_ms'].get('p50', 0):.0f} p90 {s['ttfa_ms'].get('p90', 0):.0f} ms | RTF p50 "
            f"{s['rtf'].get('p50', 0):.3f} | audio {s['reply_audio_s'].get('mean', 0):.1f} s/req, "
            f"{s['audio_s_per_s']:.1f} audio s/s, no audio {s['no_audio']}"
            if SPEECH
            else ""
        ),
        flush=True,
    )
