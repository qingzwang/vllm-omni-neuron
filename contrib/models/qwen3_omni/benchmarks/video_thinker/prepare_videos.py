"""Resize each clip to the benchmark's frame size and re-encode it (video + audio).

Frame size: at most MAX_PIXELS pixels (aspect ratio kept; 230400 = 640x360, any
orientation), then height and width aligned DOWN to multiples of 32. The server keeps
such frames as they are (HF smart_resize rounds to the nearest multiple of 32 and only
shrinks above max_pixels). Video: H.264 at the source frame rate; audio: AAC (the clip's
audio track, for use_audio_in_video).

usage: python prepare_videos.py SRC_DIR OUT_DIR [MAX_PIXELS 230400]
-> OUT_DIR/<name>.mp4, OUT_DIR/manifest.jsonl with the expected token counts at 1 fps
   (frames = floor(duration), 2 frames per temporal patch, one token per 32x32 pixels).
"""

import glob
import json
import math
import os
import sys
from fractions import Fraction

import av
import numpy as np

src, out = (os.path.expanduser(p) for p in sys.argv[1:3])
max_pixels = int(sys.argv[3]) if len(sys.argv) > 3 else 230400
os.makedirs(out, exist_ok=True)
man = []
for f in sorted(glob.glob(os.path.join(src, "**", "*.mp4"), recursive=True)):
    name = os.path.basename(f)
    with av.open(f) as ic:
        vs = ic.streams.video[0]
        h, w = vs.height, vs.width
        s = min(1.0, math.sqrt(max_pixels / (h * w)))
        H, W = int(h * s) // 32 * 32, int(w * s) // 32 * 32
        rate = vs.average_rate
        dur = float(ic.duration / 1e6)
        frames = [fr.reformat(width=W, height=H, format="yuv420p") for fr in ic.decode(video=0)]
    pcm = None
    with av.open(f) as ic:
        if ic.streams.audio:
            rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
            pcm = [r.to_ndarray().reshape(-1) for fr in ic.decode(audio=0) for r in rs.resample(fr)]
            pcm = np.concatenate(pcm + [r.to_ndarray().reshape(-1) for r in rs.resample(None)])
    with av.open(os.path.join(out, name), "w") as oc:
        ov = oc.add_stream("libx264", rate=rate)
        ov.height, ov.width, ov.pix_fmt = H, W, "yuv420p"
        ov.options = {"crf": "18", "preset": "fast"}
        oa = oc.add_stream("aac", rate=16000, layout="mono") if pcm is not None else None
        for i, fr in enumerate(frames):
            fr.pts, fr.time_base = i, Fraction(1, 1) / rate
            oc.mux(ov.encode(fr))
        oc.mux(ov.encode(None))
        if oa is not None:
            n = 1024
            for i in range(0, len(pcm), n):
                af = av.AudioFrame.from_ndarray(
                    pcm[None, i : i + n].copy(), format="flt", layout="mono"
                )
                af.sample_rate, af.pts, af.time_base = 16000, i, Fraction(1, 16000)
                oc.mux(oa.encode(af))
            oc.mux(oa.encode(None))
    has_audio = pcm is not None
    frames = max(int(dur), 1)
    grid_t = math.ceil(frames / 2)
    man.append(
        {
            "video": name,
            "src_hw": [h, w],
            "hw": [H, W],
            "seconds": round(dur, 3),
            "video_tokens_est": grid_t * (H // 32) * (W // 32),
            "audio_tokens_est": round(dur * 12.5) if has_audio else 0,
        }
    )
with open(os.path.join(out, "manifest.jsonl"), "w") as fo:
    for m in man:
        fo.write(json.dumps(m) + "\n")
t = [m["video_tokens_est"] for m in man]
print(f"{len(man)} videos; video tokens min {min(t)} mean {sum(t) / len(t):.0f} max {max(t)}")
