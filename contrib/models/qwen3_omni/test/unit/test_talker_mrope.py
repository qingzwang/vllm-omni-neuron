# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the talker's 3D M-RoPE inputs: the talker prompt ids, the positions
(HF ``get_rope_index``), and the per-frequency rotary positions fed to the prefill graphs
against HF's talker rotary embedding."""

import types

import pytest

torch = pytest.importorskip("torch")
M = pytest.importorskip("transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe")


@pytest.fixture(scope="module")
def cfg():
    """The checkpoint's config (config.json only): ``QWEN3_OMNI_MODEL_PATH``."""
    import os

    from transformers import AutoConfig

    path = os.environ.get("QWEN3_OMNI_MODEL_PATH", "")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip("set QWEN3_OMNI_MODEL_PATH to the checkpoint directory")
    return AutoConfig.from_pretrained(path)


def _prompt(cfg, image_tokens, video_tokens):
    th = cfg.talker_config  # carries the thinker's multimodal token ids
    vs, ve = th.vision_start_token_id, th.vision_start_token_id + 1  # <|vision_bos|> / _eos
    S, U, A = cfg.im_start_token_id, cfg.user_token_id, cfg.assistant_token_id
    E, NL, T = cfg.im_end_token_id, 198, 1000
    system = [S, cfg.system_token_id, NL, T, T, E, NL]
    user = [S, U, NL]
    if image_tokens:
        user += [vs] + [th.image_token_id] * image_tokens
        user += [ve]
    if video_tokens:
        user += [vs] + [th.video_token_id] * video_tokens
        user += [ve]
    user += [T] * 5 + [E, NL]
    return system + user + [S, A, NL], len(system), len(user)


def test_text_only_is_sequential(cfg):
    from qwen3_omni_neuron.speech import talker_input_ids, talker_rope_positions

    prompt, _, n_user = _prompt(cfg, 0, 0)
    ids = talker_input_ids(cfg, prompt)
    assert len(ids) == n_user + 9
    assert talker_rope_positions(cfg, ids, None) == (None, 0)


def test_positions_and_rotary_rows_match_hf(cfg):
    from qwen3_omni_neuron.speech import (
        Qwen3OmniSpeechRuntime,
        rope_axis_select,
        talker_input_ids,
        talker_rope_positions,
    )

    # image grid (t, h, w) = (1, 8, 6) -> 12 tokens; video (3, 8, 6) -> 36 tokens
    grids = {"image": [[1, 8, 6]], "video": [[3, 8, 6]], "second_per_grid": [2.0], "audio": []}
    prompt, n_sys, n_user = _prompt(cfg, 12, 36)
    ids = talker_input_ids(cfg, prompt)
    assert ids[:n_user] == prompt[n_sys : n_sys + n_user]
    pos3, delta = talker_rope_positions(cfg, ids, grids)
    N = len(ids)
    assert pos3.shape == (3, N)
    # image: t 0, h 0..3, w 0..2 after <vision_bos> at position 3
    img = pos3[:, 4:16]
    assert img[0].eq(4).all() and img[1].max() == 4 + 3 and img[2].max() == 4 + 2
    # video: t steps of second_per_grid * position_id_per_seconds
    st = 4 + 4 + 2  # after the image (max 7) + <vision_eos> 8 + <vision_bos> 9
    dt = 2 * cfg.talker_config.position_id_per_seconds
    vid = pos3[:, 18:54]
    assert sorted(set(vid[0].tolist())) == [st, st + dt, st + 2 * dt]
    assert delta == int(pos3.max().item()) + 1 - N and delta > 0
    # rotary rows (as fed to the prefill graphs) give HF's talker cos / sin
    tc = cfg.talker_config
    rt = types.SimpleNamespace(rope_sel=rope_axis_select(tc))
    rows = Qwen3OmniSpeechRuntime._rope_rows(rt, pos3, 0, N + 7)  # + 7 padding rows
    assert torch.equal(rows[N:, 0], torch.arange(N, N + 7, dtype=torch.float32))
    d, tt = 128, tc.text_config  # head_dim
    theta = getattr(tt, "rope_theta", None) or tt.rope_parameters["rope_theta"]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    fr = rows[:N] * inv[None]
    ours = torch.cat([fr, fr], -1)
    rope = M.Qwen3OmniMoeTalkerRotaryEmbedding(config=tc.text_config)
    cos, sin = rope(torch.zeros(1, N, d), pos3[:, None].long())
    torch.testing.assert_close(
        ours.cos(), cos[0].float(), atol=1e-3, rtol=0
    )  # f32 rounding of large angles
    torch.testing.assert_close(
        ours.sin(), sin[0].float(), atol=1e-3, rtol=0
    )  # f32 rounding of large angles


def test_fractional_second_per_grid_keeps_a_float_delta(cfg):
    from qwen3_omni_neuron.speech import talker_input_ids, talker_rope_positions

    grids = {"image": [], "video": [[4, 8, 6]], "second_per_grid": [2.15], "audio": []}
    prompt, _, _ = _prompt(cfg, 0, 48)
    ids = talker_input_ids(cfg, prompt)
    pos3, delta = talker_rope_positions(cfg, ids, grids)
    assert isinstance(delta, float) and delta != int(delta)
    assert abs(delta - (pos3.max().item() + 1 - len(ids))) < 1e-4
