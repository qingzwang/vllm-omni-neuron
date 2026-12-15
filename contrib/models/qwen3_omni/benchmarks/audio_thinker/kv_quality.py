"""Objective checks for a KV-cache change: passkey retrieval (6 lengths x 5 depths) and 100 arithmetic
questions (greedy, answer must contain the exact number). usage: URL=... python kv_quality.py TAG"""

import json
import os
import random
import re
import sys
import time
import urllib.request

tag = sys.argv[1]
sys.argv = sys.argv[:1]
URL = os.environ.get("URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
FILL = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back "
    "again. "
)  # ~22 tokens


def ask(prompt, speech=False, max_tokens=24):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "modalities": ["text", "audio"] if speech else ["text"],
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    ttft = None
    text = ""
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                c = (ch.get("delta") or {}).get("content")
                if (
                    c
                    and (ch.get("delta") or {}).get("audio") is None
                    and d.get("modality", "text") == "text"
                ):
                    if ttft is None:
                        ttft = time.time() - t0
                    text += c
    return ttft, time.time() - t0, text, usage


rng = random.Random(1)
ok_pk = []
for n in (1000, 4000, 8000, 16000, 24000, 29000):
    for t in range(5):
        key = rng.randint(10000, 99999)
        reps = max(1, n // 22)
        pos = int(reps * (0.05 + 0.225 * t))  # depth 5%, 27.5%, 50%, 72.5%, 95%
        parts = [FILL] * reps
        parts.insert(pos, f" The pass key is {key}. Remember it. {key} is the pass key. ")
        prompt = (
            "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it.\n"
            + "".join(parts)
            + "\nWhat is the pass key? Answer with the number only."
        )
        _, _, text, _ = ask(prompt)
        ok_pk.append(str(key) in text)
        print(f"{tag} PASSKEY len {n} depth {t} ok {ok_pk[-1]} | {text.strip()[:30]!r}", flush=True)
ok_ar = []
for i in range(100):
    a, b = rng.randint(100, 9999), rng.randint(10, 999)
    q, ans = (f"{a} * {b}", a * b) if i % 2 == 0 else (f"{a} + {b} * {rng.randint(2, 99)}", None)
    if ans is None:
        x, rest = q.split(" + ")
        y, z = rest.split(" * ")
        ans = int(x) + int(y) * int(z)
    _, _, text, _ = ask(f"Compute {q}. Answer with the number only, no other text.", max_tokens=16)
    got = re.sub(r"[,\s]", "", text)
    ok_ar.append(str(ans) in got)
print(
    f"{tag} RESULT passkey {sum(ok_pk)}/{len(ok_pk)} arithmetic {sum(ok_ar)}/{len(ok_ar)}",
    flush=True,
)
