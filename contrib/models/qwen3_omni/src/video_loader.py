# SPDX-License-Identifier: Apache-2.0
"""``pyav`` video loader: vLLM's uniform sampling, decoded with PyAV's multithreaded FFmpeg.

vLLM's default ``opencv`` loader decodes every frame on one stream; with the image's
FFmpeg-less environment ``torchcodec`` cannot load. PyAV bundles FFmpeg and decodes with
frame threading, about 2x faster on 240p H.264 (45 vs 86 ms for a ~10 s clip). The frame
indices, the source metadata (container frame count, average rate) and the HF metadata are
the same as ``opencv``'s, so the sampled frames are the same frames.

Select it with ``media_io_kwargs: {video: {video_backend: pyav, ...}}``.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np


def register() -> None:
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
                wanted, last = set(want), max(want)
                frames, valid = [], []
                for i, fr in enumerate(c.decode(st)):
                    if i in wanted:
                        frames.append(fr.to_ndarray(format="rgb24"))
                        valid.append(i)
                    if i >= last:
                        break
            return np.stack(frames), cls.create_hf_metadata(
                source=src, video_backend="pyav", valid_frame_indices=valid
            )
