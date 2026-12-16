"""Image inputs from the prepared videos: the middle frame of each video, as JPEG (quality 95).
usage: python prepare_images.py VIDEO_DIR OUT_DIR [N]
VIDEO_DIR is the output of prepare_videos.py; frames are already <= 230400 pixels with H, W
multiples of 32. Writes OUT_DIR/manifest.jsonl (image, hw, image_tokens_est = H/32 * W/32)."""

import json
import os
import sys

import av

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
os.makedirs(f"{out}/img", exist_ok=True)
rows = [json.loads(line) for line in open(f"{src}/manifest.jsonl")][:n]
with open(f"{out}/manifest.jsonl", "w") as f:
    for r in rows:
        path = r["video"] if os.path.isabs(r["video"]) else f"{src}/{r['video']}"
        with av.open(path) as c:
            frames = list(c.decode(video=0))
        img = frames[len(frames) // 2].to_image()
        name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
        img.save(f"{out}/img/{name}", quality=95)
        w, h = img.size
        f.write(
            json.dumps(
                {"image": f"img/{name}", "hw": [h, w], "image_tokens_est": (h // 32) * (w // 32)}
            )
            + "\n"
        )
print(len(rows), "images ->", out)
