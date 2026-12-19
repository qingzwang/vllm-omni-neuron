# SPDX-License-Identifier: Apache-2.0
"""A request rejected after multimodal processing must not leave entries in the frontend
(P0) multimodal cache. The engine never got those items, so a later request with the
same media would send only the hash and fail with a cache miss."""

import types

import pytest

pytest.importorskip("vllm.renderers.base", reason="vllm not installed")


@pytest.fixture
def patched(monkeypatch):
    from qwen3_omni_neuron import mm_cache
    from vllm.renderers.base import BaseRenderer
    from vllm.v1.engine.input_processor import InputProcessor

    def fake_mm(self, *a, **k):
        raise ValueError("use_audio_in_video requires equal number of audio and video items")

    def fake_pi(self, request_id, prompt, *a, **k):
        raise ValueError("One audio item in this request produces 2000 embedding tokens")

    monkeypatch.setattr(BaseRenderer, "_process_multimodal", fake_mm)
    monkeypatch.setattr(InputProcessor, "process_inputs", fake_pi)
    mm_cache.drop_frontend_mm_cache_on_reject()
    return BaseRenderer, InputProcessor


def test_processor_reject_clears_frontend_cache(patched):
    BaseRenderer, _ = patched
    cleared = []
    renderer = types.SimpleNamespace(clear_mm_cache=lambda: cleared.append(1))
    with pytest.raises(ValueError, match="use_audio_in_video"):
        BaseRenderer._process_multimodal(renderer, [1, 2], {})
    assert cleared == [1]


def test_validate_reject_invalidates_request_hashes(patched):
    _, InputProcessor = patched
    dropped = []
    cache = types.SimpleNamespace(invalidate=dropped.append)
    proc = types.SimpleNamespace(renderer=types.SimpleNamespace(mm_processor_cache=cache))
    prompt = {"type": "multimodal", "mm_hashes": {"video": ["v0"], "audio": ["a0", "a1"]}}
    with pytest.raises(ValueError, match="embedding tokens"):
        InputProcessor.process_inputs(proc, "req-0", prompt, None, ())
    assert sorted(dropped) == ["a0", "a1", "v0"]
