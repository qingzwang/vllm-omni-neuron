# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the encoder budgets: the per-step budget is the vision tower's (an audio
step larger than one audio bucket is encoded in runs), and the request check bounds one
audio clip by the audio tower's largest bucket."""

import os
import types

import pytest

pytest.importorskip("vllm_neuron.model.neuron_config", reason="vllm_neuron not installed")

AUDIO = {"encoder_attention_block_size": 128, "num_encoder_input_buckets": [1, 4, 8, 16]}


@pytest.fixture(scope="module")
def hf():
    from transformers import AutoConfig

    path = os.environ.get("QWEN3_OMNI_MODEL_PATH", "")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip("set QWEN3_OMNI_MODEL_PATH to the checkpoint directory")
    return AutoConfig.from_pretrained(path)


def _audio_nc():
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    nc = EncoderNeuronConfig.from_dict(dict(AUDIO))
    nc.resolve_tp_dp(4)
    return nc


def test_step_budget_is_vision(hf):
    from qwen3_omni_neuron.config import pinned_vllm_config
    from qwen3_omni_neuron.thinker import NeuronQwen3OmniThinkerForCausalLM
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    vision = EncoderNeuronConfig.from_dict(
        {"encoder_attention_block_size": 512, "encoder_graph_shapes": [[512, 4], [2048, 8]]}
    )
    vc = types.SimpleNamespace(
        additional_config={"audio_encoder_neuron_config": dict(AUDIO)},
        parallel_config=types.SimpleNamespace(world_size=4),
    )
    budget = NeuronQwen3OmniThinkerForCausalLM.get_max_encoder_embed_budget
    with pinned_vllm_config(vc):
        assert budget(hf, vision) == 2048 * 8 // 4
        assert 0 < budget(hf, None) < 2048  # no vision tower: the audio tower bounds a step


def test_audio_clip_limit_in_request_check(hf):
    from qwen3_omni_neuron.config import audio_embed_budget, pin_config_for_platform_checks
    from vllm_neuron.vllm.platform import NeuronPlatform

    pin_config_for_platform_checks()
    limit = audio_embed_budget(hf, _audio_nc())
    saved = getattr(NeuronPlatform, "_q3o_audio_item_limit", None)
    NeuronPlatform._q3o_audio_item_limit = limit
    try:
        pos = types.SimpleNamespace(get_num_embeds=lambda: limit + 1)
        with pytest.raises(ValueError, match="compiled audio encoder"):
            NeuronPlatform.validate_request(
                {"mm_placeholders": {"audio": [pos]}}, types.SimpleNamespace()
            )
    finally:
        NeuronPlatform._q3o_audio_item_limit = saved


def test_audio_step_split_into_runs(hf):
    from qwen3_omni_neuron.thinker import NeuronQwen3OmniThinkerForCausalLM
    from vllm_neuron.model.qwen3_asr.config import Qwen3ASRAudioConfig

    ac = Qwen3ASRAudioConfig.from_hf_config(hf.thinker_config.audio_config, _audio_nc())
    fake = types.SimpleNamespace(config=types.SimpleNamespace(audio_config=ac))
    runs = NeuronQwen3OmniThinkerForCausalLM._audio_runs
    assert runs(fake, [1000, 1000]) == [(0, 2)]
    # four 60 s clips (100 mel frames / s) need more blocks than one 16-block graph holds
    r = runs(fake, [6000] * 4)
    assert len(r) > 1 and r[0][0] == 0 and r[-1][1] == 4
    assert all(r[i][1] == r[i + 1][0] for i in range(len(r) - 1))
    with pytest.raises(ValueError, match="does not fit"):
        runs(fake, [60000])  # one 10 min clip fits no bucket


def test_overlapping_items_must_fit_encoder_cache():
    from qwen3_omni_neuron.config import _check_overlapping_items

    def pos(offset, length, n):
        return types.SimpleNamespace(offset=offset, length=length, get_num_embeds=lambda: n)

    # audio-in-video: interleaved placeholders -> both items cached together
    aiv = {"video": [pos(10, 2400, 1729)], "audio": [pos(40, 2300, 430)]}
    with pytest.raises(ValueError, match="encoder cache holds 2048"):
        _check_overlapping_items(aiv, 2048)
    _check_overlapping_items(aiv, 4096)
    # separate items are encoded one after another
    _check_overlapping_items({"video": [pos(10, 1800, 1729)], "audio": [pos(1900, 450, 430)]}, 2048)


def test_long_video_encoded_in_frame_runs(hf, monkeypatch):
    import torch
    from qwen3_omni_neuron import thinker as T
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    nc = EncoderNeuronConfig.from_dict(
        {"encoder_attention_block_size": 512, "encoder_graph_shapes": [[512, 4], [2048, 16]]}
    )
    nc.resolve_tp_dp(4)
    m = T.NeuronQwen3OmniThinkerForCausalLM.__new__(T.NeuronQwen3OmniThinkerForCausalLM)
    vc = types.SimpleNamespace(neuron_config=nc, spatial_merge_size=2)
    object.__setattr__(m, "config", types.SimpleNamespace(vision_config=vc))

    class Cache:
        block_size = 1

        def __init__(self):
            self.allocs = []

        def allocate(self, h, tpb):
            self.allocs.append((h, len(tpb)))
            return list(range(1000, 1000 + len(tpb)))

    calls = []

    def fake_embed(self, encoder_cache, mm_hashes, pixel_values_videos, video_grid_thw):
        t, h, w = video_grid_thw[0].tolist()
        assert pixel_values_videos.shape[0] == t * h * w
        calls.append((t, encoder_cache.allocate(mm_hashes[0], [1] * (t * h * w // 4))))

    monkeypatch.setattr(T.Qwen3VLGenerationMixin, "embed_multimodal", fake_embed)
    t, h, w = 60, 30, 30  # 120 s at 1 fps, 900-patch frames
    cache = Cache()
    kw = {
        "pixel_values_videos": torch.zeros(t * h * w, 4),
        "video_grid_thw": torch.tensor([[t, h, w]]),
    }
    T.NeuronQwen3OmniThinkerForCausalLM._embed_vision(m, cache, ["v"], kw)
    assert len(calls) > 1 and sum(c[0] for c in calls) == t
    assert cache.allocs == [("v", t * h * w // 4)]  # reserved once for the whole video
    got = [b for _, blocks in calls for b in blocks]
    assert got == list(range(1000, 1000 + t * h * w // 4))  # runs cover the item's blocks in order
