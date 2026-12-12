# SPDX-License-Identifier: Apache-2.0
"""Chat client for the Qwen3-Omni Neuron server: text (+ optional wav) in, text + speech out.

    python client.py "What is the capital of France?"
    python client.py --audio question.wav --out answer.wav
    python client.py --no-stream --text-only "Summarize this." --audio clip.wav

Streaming prints the time to first text token and first audio chunk.
"""

import argparse
import base64
import json
import time

import numpy as np
import requests

SAMPLE_RATE = 24000  # code2wav output, pcm16 mono


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--audio", help="wav file sent as input_audio")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", help="served model name (default: the server's first model)")
    ap.add_argument("--out", default="answer.wav")
    ap.add_argument("--voice", default="Ethan")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--text-only", action="store_true", help="do not request speech")
    ap.add_argument("--no-stream", action="store_true")
    args = ap.parse_args()

    content = []
    if args.audio:
        data = base64.b64encode(open(args.audio, "rb").read()).decode()
        content.append({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
    if args.question or not content:
        content.append({"type": "text", "text": args.question or "Hello!"})
    if args.model is None:
        models_url = args.url.split("/v1/")[0] + "/v1/models"
        args.model = requests.get(models_url, timeout=30).json()["data"][0]["id"]
    stream = not args.no_stream
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text"] if args.text_only else ["text", "audio"],
        "stream": stream,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "audio": {"format": "pcm" if stream else "wav", "voice": args.voice},
    }
    t0 = time.time()
    r = requests.post(args.url, json=body, stream=stream, timeout=600)
    if not r.ok:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:500]}")

    if not stream:
        j = r.json()
        for ch in j["choices"]:
            msg = ch.get("message") or {}
            if msg.get("content"):
                print(msg["content"])
            audio = msg.get("audio")
            if audio and audio.get("data"):
                open(args.out, "wb").write(base64.b64decode(audio["data"]))
                print("wrote", args.out)
        print(f"total {time.time() - t0:.2f} s")
        return

    text, pcm, t_text, t_audio = "", [], None, None
    for line in r.iter_lines():
        if not line or not line.startswith(b"data: "):
            continue
        payload = line[6:]
        if payload == b"[DONE]":
            break
        j = json.loads(payload)
        for ch in j.get("choices", []):
            c = (ch.get("delta") or {}).get("content")
            if not c:
                continue
            if j.get("modality") == "audio":
                t_audio = t_audio or time.time() - t0
                pcm.append(np.frombuffer(base64.b64decode(c), np.int16))
            else:
                t_text = t_text or time.time() - t0
                text += c
    total = time.time() - t0
    print(text)
    wav = np.concatenate(pcm) if pcm else np.zeros(0, np.int16)
    dur = len(wav) / SAMPLE_RATE
    print(
        f"first text {t_text and f'{t_text:.3f}'} s | first audio {t_audio and f'{t_audio:.3f}'} s | "
        f"total {total:.2f} s | speech {dur:.2f} s"
    )
    if len(wav):
        import soundfile as sf

        sf.write(args.out, wav, SAMPLE_RATE)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
