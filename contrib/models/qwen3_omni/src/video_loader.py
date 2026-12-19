# SPDX-License-Identifier: Apache-2.0
"""``pyav`` video loader: vLLM's uniform sampling, decoded with PyAV's multithreaded FFmpeg.

vLLM's default ``opencv`` loader decodes every frame on one stream; with the image's
FFmpeg-less environment ``torchcodec`` cannot load. PyAV bundles FFmpeg and decodes with
frame threading, about 2x faster on 240p H.264 (45 vs 86 ms for a ~10 s clip). The frame
indices, the source metadata (container frame count, average rate) and the HF metadata are
the same as ``opencv``'s, so the sampled frames are the same frames.

Select it with ``media_io_kwargs: {video: {video_backend: pyav, ...}}``.

Long videos (more than one keyframe) are decoded in keyframe segments on a few threads,
straight into the output array: a frame's index is the rank of its timestamp among the
stream's packets, which is its index in decode order. The frames are the same frames, byte
for byte; any missing frame falls back to the one-stream decode. The HF video processor's
resize also runs on a few threads, split along the frame axis (``parallel_video_resize``).
For a 120 s 720p clip both steps go from about 0.3 s each to below 0.15 s.
"""

from __future__ import annotations

import bisect
import io
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

_THREADS = 8
_pool: ThreadPoolExecutor | None = None


def _executor() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(_THREADS, thread_name_prefix="q3o-video")
    return _pool


def _decode_sequential(data: bytes, want: list[int]) -> dict:
    import av

    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        wanted, last, out = set(want), max(want), {}
        for i, fr in enumerate(c.decode(st)):
            if i in wanted:
                out[i] = fr.to_ndarray(format="rgb24")
            if i >= last:
                break
    return out


def _decode_parallel(data: bytes, want: list[int]) -> dict | None:
    """Frames ``want`` (decode-order indices) decoded in keyframe segments on threads, or
    None when the stream has one keyframe or packets without timestamps."""
    import av

    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        pts, keys = [], []
        for p in c.demux(st):
            if p.size == 0:
                continue  # flush packet
            if p.pts is None:
                return None
            pts.append(p.pts)
            if p.is_keyframe:
                keys.append(p.pts)
    pts.sort()
    keys.sort()
    if len(keys) < 2:
        return None
    rank = {t: i for i, t in enumerate(pts)}
    if len(rank) != len(pts):
        return None  # duplicate timestamps
    kidx = [bisect.bisect_left(pts, k) for k in keys]
    segs = []
    for j, k in enumerate(keys):
        hi = kidx[j + 1] if j + 1 < len(keys) else len(pts)
        w = [i for i in want if kidx[j] <= i < hi]
        if w:
            segs.append((k, w))
    if not segs:
        return None
    per = -(-len(segs) // _THREADS)
    groups = [segs[i : i + per] for i in range(0, len(segs), per)]

    def work(grp):
        res = {}
        with av.open(io.BytesIO(data)) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            c.seek(grp[0][0], stream=st, backward=True, any_frame=False)
            w = {i for _, ws in grp for i in ws}
            last = max(w)
            for fr in c.decode(st):
                i = rank.get(fr.pts)
                if i is None:
                    continue
                if i in w:
                    res[i] = fr.to_ndarray(format="rgb24")
                if i >= last:
                    break
        return res

    out = {}
    for r in _executor().map(work, groups):
        out.update(r)
    return out


def parallel_video_resize() -> None:
    """Run the HF torchvision resize of a video ([..., T, C, H, W]) in frame chunks on
    threads. The result is identical: resize works on each frame independently."""
    try:
        import torch
        from transformers.image_processing_backends import TorchvisionBackend
    except ImportError:
        return
    if getattr(TorchvisionBackend.resize, "_q3o_parallel", False):
        return
    orig = TorchvisionBackend.resize

    def resize(self, image, size, *args, **kwargs):
        if not isinstance(image, torch.Tensor) or image.dim() < 4 or image.shape[-4] < 16:
            return orig(self, image, size, *args, **kwargs)
        parts = image.chunk(_THREADS, dim=-4)
        outs = list(_executor().map(lambda x: orig(self, x, size, *args, **kwargs), parts))
        return torch.cat(outs, dim=-4)

    resize._q3o_parallel = True
    TorchvisionBackend.resize = resize


def register() -> None:
    parallel_video_resize()
    from vllm.multimodal.video import VIDEO_LOADER_REGISTRY, VideoBackend
    from vllm.multimodal.video_decoders.base import VideoSourceMetadata, VideoTargetMetadata

    if "pyav" in getattr(VIDEO_LOADER_REGISTRY, "name2class", {}):
        return

    @VIDEO_LOADER_REGISTRY.register("pyav")
    class PyAVVideoBackend(VideoBackend):
        @classmethod
        def load_bytes(
            cls,
            data: bytes,
            num_frames: int = -1,
            fps: int = -1,
            max_duration: int = 300,
            frame_recovery: bool = False,
            **kwargs: Any,
        ):
            import av

            with av.open(io.BytesIO(data)) as c:
                st = c.streams.video[0]
                st.thread_type = "AUTO"
                total = int(st.frames)
                rate = float(st.average_rate or 0)
                if total <= 0:  # no container count: decode to count (rare)
                    total = sum(1 for _ in c.decode(st))
                    c.seek(0)
                src = VideoSourceMetadata(
                    total_frames_num=total,
                    original_fps=rate,
                    duration=total / rate if rate > 0 else 0,
                )
                want = cls.compute_frames_index_to_sample(
                    src,
                    VideoTargetMetadata(num_frames=num_frames, fps=fps, max_duration=max_duration),
                )
                want = [int(i) for i in want]
                if total > 1 and len(want) > 1:
                    got = _decode_parallel(data, list(want))
                    if got is None or any(i not in got for i in want):
                        got = None
                else:
                    got = None
            if got is None:
                got = _decode_sequential(data, list(want))
            valid = [i for i in sorted(set(want)) if i in got]
            first = got[valid[0]]
            frames = np.empty((len(valid),) + first.shape, dtype=first.dtype)
            for k, i in enumerate(valid):
                frames[k] = got[i]
            return frames, cls.create_hf_metadata(
                source=src, video_backend="pyav", valid_frame_indices=valid
            )
