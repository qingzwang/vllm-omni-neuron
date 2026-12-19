# SPDX-License-Identifier: Apache-2.0
"""The talker prefill built in pieces (split deployment: user rows follow the thinker's
prefill chunks, the assistant rows its first token) runs the same rows in the same chunks as
the whole-prompt prefill."""

import os
import types

import pytest
import torch

pytest.importorskip("vllm_neuron.model.neuron_config", reason="vllm_neuron not installed")

H = 8


@pytest.fixture(scope="module")
def cfg():
    from transformers import AutoConfig

    path = os.environ.get("QWEN3_OMNI_MODEL_PATH", "")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip("set QWEN3_OMNI_MODEL_PATH to the checkpoint directory")
    return AutoConfig.from_pretrained(path)


def _text_projection(ids):
    ids = torch.tensor(ids, dtype=torch.float32)
    return torch.stack([ids * (k + 1) for k in range(H)], 1).to(torch.bfloat16)


def _mm_projection(positions):
    p = torch.tensor(positions, dtype=torch.float32)
    return torch.stack([-p - k for k in range(H)], 1).to(torch.bfloat16)


def _prompt(cfg, n_video):
    c, t = cfg, cfg.thinker_config
    sys_ = [c.im_start_token_id, 8948, 198, 2610, 525, c.im_end_token_id, 198]
    user = [c.im_start_token_id, c.user_token_id, 198, t.vision_start_token_id]
    user += [t.video_token_id] * n_video + [t.vision_end_token_id, 9707, c.im_end_token_id, 198]
    return sys_ + user + [c.im_start_token_id, c.assistant_token_id, 198]


def test_rows_match_whole_prompt_assembly(cfg):
    from qwen3_omni_neuron.speech import (
        assemble_talker_inputs,
        talker_assistant_rows,
        talker_user_positions,
        talker_user_rows,
    )

    prompt = _prompt(cfg, 50)
    codec_emb = torch.randn(cfg.talker_config.text_config.vocab_size, H).to(torch.bfloat16)
    whole, _, pad = assemble_talker_inputs(
        cfg, codec_emb, prompt, [9707, 0], _text_projection, "ethan", _mm_projection
    )
    user = talker_user_positions(cfg, prompt)
    pieces = [
        talker_user_rows(cfg, prompt, user[a:b], _text_projection, _mm_projection)
        for a, b in ((0, 7), (7, 40), (40, len(user)))
    ]
    tail, pad2 = talker_assistant_rows(cfg, codec_emb, prompt, 9707, _text_projection, "ethan")
    assert torch.equal(torch.cat(pieces + [tail]), whole)
    assert torch.equal(pad, pad2)


class _FakeRuntime:
    """Records the talker prefill graph calls; everything else is a no-op."""

    CHUNK_ROWS = (2048, 4096)
    CTE_BUCKETS = (64, 128, 256, 512)
    BLOCK = 32

    def __init__(self, cfg):
        self.cfg, self.rank, self.calls = cfg, 0, []
        self.codec_emb = torch.randn(cfg.talker_config.text_config.vocab_size, H).to(torch.bfloat16)
        self.talker_s_max, self.vocab, self.n_groups = 65536, 16, 16
        self.cp_emb = [torch.zeros(4, H)]
        self.free_rows = [0, 1]
        self.state = types.SimpleNamespace(pad_row=9)
        self.pool = types.SimpleNamespace(
            n_blocks=10**6, block=32, available=lambda: 10**9, alloc=lambda n: [1] * (n // 32 + 1)
        )
        self._text_projection = _text_projection
        self._mm_projection = _mm_projection

    def chunk_rows(self, Np):
        return next((c for c in self.CHUNK_ROWS if Np <= c), self.CHUNK_ROWS[-1])

    def _bucket(self, n):
        return n

    def reset_row(self, row):
        pass

    def _talker_chunk(self, rows, c0, blocks, ctx, row, C, pos3=None):
        self.calls.append(("chunk", c0, C, rows.clone()))
        return torch.zeros(1)

    def _talker_cte(self, rows, blocks, row, pos3=None):
        self.calls.append(("cte", 0, rows.shape[0], rows.clone()))

    def talker_prefill(self, rows, blocks, row, pos3=None):
        from qwen3_omni_neuron.speech import Qwen3OmniSpeechRuntime

        return Qwen3OmniSpeechRuntime.talker_prefill(self, rows, blocks, row, pos3)

    SYNC_EVERY = 8


@pytest.mark.parametrize("n_video", [100, 3000, 9000])
def test_incremental_prefill_runs_the_same_chunks(cfg, n_video):
    from qwen3_omni_neuron.speech import SpeechStreamer, assemble_talker_inputs

    prompt = _prompt(cfg, n_video)
    # whole prompt
    rt = _FakeRuntime(cfg)
    st = SpeechStreamer(rt, thinker_eos=cfg.im_end_token_id)
    st.add("a", prompt, 9707, capture_rows=lambda pos: pos)
    st.activate_pending()
    whole = rt.calls
    # in pieces: the thinker's 4096-token chunks, then the first token
    rt2 = _FakeRuntime(cfg)
    st2 = SpeechStreamer(rt2, thinker_eos=cfg.im_end_token_id)
    s = st2.begin("a", prompt)
    st2.activate_pending()  # the server loop activates it right away
    assert s.active
    for upto in range(4096, len(prompt), 4096):
        st2.part("a", upto, _mm_projection)
        assert s.inc is not None
    st2.final("a", 9707, _mm_projection)
    assert s.inc is None and s.output_ids == [9707]
    assert [c[:3] for c in rt2.calls] == [c[:3] for c in whole]
    for a, b in zip(rt2.calls, whole):
        assert torch.equal(a[3], b[3])
    rows, _, _ = assemble_talker_inputs(
        cfg, rt.codec_emb, prompt, [9707, 0], _text_projection, "ethan", _mm_projection
    )
    assert s.Np == rows.shape[0]
