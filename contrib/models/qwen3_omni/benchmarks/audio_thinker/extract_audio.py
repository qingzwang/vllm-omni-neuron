"""Extract each clip's audio track as 16 kHz mono 16-bit WAV (PyAV decode + resample) and write manifest.jsonl.
usage: python extract_audio.py [VIDEO_DIR (~/user_video/240p)] [OUT_DIR (~/audio_bench)]"""

import glob
import json
import os
import sys

import av
import numpy as np
import soundfile as sf

src = sorted(
    glob.glob(
        os.path.join(
            os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/user_video/240p"),
            "**",
            "*.mp4",
        ),
        recursive=True,
    )
)
OUT = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/audio_bench")
out = os.path.join(OUT, "wav")
man = []
for f in src:
    with av.open(f) as c:
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []
        for fr in c.decode(st):
            for r in rs.resample(fr):
                chunks.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            chunks.append(r.to_ndarray().reshape(-1))
        orig_rate, orig_ch = st.rate, st.channels
    pcm = np.concatenate(chunks).astype(np.int16)
    name = os.path.splitext(os.path.basename(f))[0] + ".wav"
    sf.write(os.path.join(out, name), pcm, 16000, subtype="PCM_16")
    dur = len(pcm) / 16000
    man.append(
        {
            "wav": name,
            "video": os.path.relpath(f, os.path.expanduser("~/user_video")),
            "seconds": round(dur, 3),
            "audio_tokens_est": round(dur * 12.5),
            "orig_rate": orig_rate,
            "orig_channels": orig_ch,
        }
    )
with open(os.path.join(OUT, "manifest.jsonl"), "w") as fo:
    for m in man:
        fo.write(json.dumps(m) + "\n")
d = np.array([m["seconds"] for m in man])
t = d * 12.5
print(
    f"{len(man)} wavs; seconds min {d.min():.1f} mean {d.mean():.1f} max {d.max():.1f}; tokens(12.5/s) min {t.min():.0f} mean {t.mean():.0f} max {t.max():.0f}"
)
print("orig rates:", sorted({(m["orig_rate"], m["orig_channels"]) for m in man}))
