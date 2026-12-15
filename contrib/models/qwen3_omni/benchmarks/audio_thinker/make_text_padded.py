"""Pad each short audio clip with reference text so the whole prompt is LO-HI tokens.

For each clip of extract_audio.py's manifest (fixed shuffled order, seed 0), draws a target prompt
length uniform in [LO, HI] and prepends a window of the text corpus so that
text tokens = target - audio tokens (12.5/s) - chat template. The window starts at a random token
offset of the tokenized corpus, so every request gets different text (prefix caching is off anyway).
usage: python make_text_padded.py MODEL_DIR AUDIO_DIR CORPUS.txt OUT_DIR [LO 6000] [HI 10000] [OVERHEAD 31]
-> OUT_DIR/manifest.jsonl (manifest entries plus "text", "target_tokens") and OUT_DIR/wav -> AUDIO_DIR/wav."""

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
clips = [json.loads(line) for line in open(os.path.join(audio_dir, "manifest.jsonl"))]
rng = random.Random(0)
rng.shuffle(clips)
os.makedirs(out, exist_ok=True)
if not os.path.exists(os.path.join(out, "wav")):
    os.symlink(os.path.join(audio_dir, "wav"), os.path.join(out, "wav"))
with open(os.path.join(out, "manifest.jsonl"), "w") as f:
    for c in clips:
        target = rng.randint(lo, hi)
        n = target - c["audio_tokens_est"] - overhead
        s = rng.randrange(0, len(ids) - n)
        c = dict(c, target_tokens=target, text=tok.decode(ids[s : s + n]))
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"{len(clips)} prompts, target {lo}-{hi} tokens, corpus {len(ids)} tokens")
