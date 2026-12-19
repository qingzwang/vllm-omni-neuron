# SPDX-License-Identifier: Apache-2.0
"""The keyframe-parallel PyAV decode returns the same frames as the one-stream decode, and
the threaded resize the same pixels as one resize call."""

import io

import numpy as np
import pytest

av = pytest.importorskip("av")


def _video(seconds=6, fps=24, gop=24):
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = 320, 192, "yuv420p"
        st.codec_context.gop_size = gop
        st.codec_context.options = {"bf": "2"}
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (192, 320, 3), dtype=np.uint8)
        for k in range(seconds * fps):
            img = np.roll(base, 3 * k, axis=1)
            for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)
    return buf.getvalue()


def test_parallel_decode_matches_sequential():
    from qwen3_omni_neuron.video_loader import _decode_parallel, _decode_sequential

    data = _video()
    want = list(range(0, 144, 24)) + [143]
    par = _decode_parallel(data, want)
    seq = _decode_sequential(data, want)
    assert par is not None and sorted(par) == sorted(seq) == sorted(set(want))
    for i in seq:
        assert np.array_equal(par[i], seq[i]), i


def test_one_keyframe_falls_back():
    from qwen3_omni_neuron.video_loader import _decode_parallel

    assert _decode_parallel(_video(seconds=2, gop=1000), [0, 24]) is None


def test_threaded_resize_is_identical():
    torch = pytest.importorskip("torch")
    from qwen3_omni_neuron.video_loader import parallel_video_resize
    from transformers.image_processing_backends import TorchvisionBackend
    from transformers.image_utils import SizeDict

    x = torch.randint(0, 255, (1, 40, 3, 96, 160), dtype=torch.uint8)
    size = SizeDict(height=64, width=96)
    orig = TorchvisionBackend.resize
    ref = orig(TorchvisionBackend(), x, size, resample=3)
    parallel_video_resize()
    try:
        out = TorchvisionBackend.resize(TorchvisionBackend(), x, size, resample=3)
        assert out.shape == (1, 40, 3, 64, 96) and torch.equal(out, ref)
    finally:
        TorchvisionBackend.resize = orig
