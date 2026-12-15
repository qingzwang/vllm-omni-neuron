"""Greedy text for the first N clips (natural stop, max 600 tokens), 4 at a time -> JSONL.
usage: URL=... python greedy_collect.py OUT.jsonl [N]"""

import json
import os
import sys
import threading

sys.argv, out_path = sys.argv, sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
os.environ["IGNORE_EOS"] = "0"
src = (
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_audio.py"))
    .read()
    .split("out_dir = sys.argv[1]")[0]
)
g = {"__name__": "x"}
exec(src, g)
clips = sorted(g["clips"], key=lambda c: c["wav"])[:N]
res, lock, it = {}, threading.Lock(), iter(range(N))


def w():
    while True:
        with lock:
            i = next(it, None)
        if i is None:
            return
        r = g["one"](clips[i])
        with lock:
            res[i] = r


th = [threading.Thread(target=w) for _ in range(4)]
[t.start() for t in th]
[t.join() for t in th]
with open(out_path, "w") as f:
    for i in range(N):
        r = res[i]
        f.write(
            json.dumps(
                {
                    "idx": i,
                    "wav": r["wav"],
                    "text": r["text_full"],
                    "out": r["completion_tokens"],
                    "err": r["err"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
print("done", N, "errors", sum(1 for r in res.values() if r["err"]))
