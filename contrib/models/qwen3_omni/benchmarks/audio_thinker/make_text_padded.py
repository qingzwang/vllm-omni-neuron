"""Pad each media item with reference text so the whole prompt is LO-HI tokens.

For each entry of a media manifest (fixed shuffled order, seed 0), draws a target prompt length
uniform in [LO, HI] and prepends a window of the text corpus so that
text tokens = target - media tokens - chat template. The window starts at a random token offset
of the tokenized corpus, so every request gets different text (prefix caching is off anyway).
Media tokens = the sum of the manifest fields in env MM_TOKEN_KEYS (default audio_tokens_est;
video + its audio track: video_tokens_est,audio_tokens_est).
usage: python make_text_padded.py MODEL_DIR MEDIA_DIR CORPUS.txt OUT_DIR [LO 6000] [HI 10000] [OVERHEAD 31]
MEDIA_DIR: extract_audio.py's output (wav/) or ../video_thinker/prepare_videos.py's (*.mp4).
-> OUT_DIR/manifest.jsonl (manifest entries plus "text", "target_tokens"; video / image paths made
absolute) and OUT_DIR/wav -> MEDIA_DIR/wav when MEDIA_DIR has one."""

import json
import os
import random
import sys

from transformers import AutoTokenizer

model, audio_dir, corpus, out = (os.path.expanduser(p) for p in sys.argv[1:5])
lo = int(sys.argv[5]) if len(sys.argv) > 5 else 6000
hi = int(sys.argv[6]) if len(sys.argv) > 6 else 10000
overhead = int(sys.argv[7]) if len(sys.argv) > 7 else 31  # chat template + instruction tokens
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
ids = tok(open(corpus).read(), add_special_tokens=False)["input_ids"]
assert len(ids) > hi, f"corpus has {len(ids)} tokens, need > {hi}"
keys = os.environ.get("MM_TOKEN_KEYS", "audio_tokens_est").split(",")
clips = [json.loads(line) for line in open(os.path.join(audio_dir, "manifest.jsonl"))]
rng = random.Random(0)
rng.shuffle(clips)
os.makedirs(out, exist_ok=True)
if os.path.isdir(os.path.join(audio_dir, "wav")) and not os.path.exists(os.path.join(out, "wav")):
    os.symlink(os.path.join(audio_dir, "wav"), os.path.join(out, "wav"))
with open(os.path.join(out, "manifest.jsonl"), "w") as f:
    for c in clips:
        target = rng.randint(lo, hi)
        n = target - sum(c[k] for k in keys) - overhead
        if "wav" not in c:  # bench_audio.py resolves media paths against DATA
            for k in ("video", "image"):
                if k in c:
                    c[k] = os.path.join(os.path.abspath(audio_dir), c[k])
        s = rng.randrange(0, len(ids) - n)
        c = dict(c, target_tokens=target, text=tok.decode(ids[s : s + n]))
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"{len(clips)} prompts, target {lo}-{hi} tokens, corpus {len(ids)} tokens")
