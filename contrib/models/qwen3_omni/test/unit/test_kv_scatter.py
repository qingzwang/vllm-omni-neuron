# SPDX-License-Identifier: Apache-2.0
"""NKI CPU-simulator check of kernels/kv_scatter.py (the talker's FP8 paged KV write with K's
RMSNorm + rope + FP8 cast fused) against the torch path it replaces: HF RMSNorm, rotate-half
rope, clamp + FP8 cast, ``index_put_`` into the packed-K [blocks, n, BLOCK/2, d, 2] and
V [blocks, n, BLOCK, d] layouts, with padding rows on scratch block 0."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")

POOL, NKV, BLOCK, D = 24, 2, 32, 128
EPS, FP8_MAX = 1e-6, 240.0


def _ref_k(k_raw, w, cos, sin):
    """speech.py's torch K path: [S, n, d] bf16 -> bf16 after norm + rope."""
    xf = k_raw.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    kn = w * xf.to(torch.bfloat16)
    h = D // 2
    rot = torch.cat([-kn[..., h:], kn[..., :h]], -1).float()
    return (kn.float() * cos[:, None] + rot * sin[:, None]).to(torch.bfloat16)


@pytest.mark.parametrize("S,n", [(64, 64), (256, 200), (512, 302)])
def test_kv_scatter_matches_torch_path(monkeypatch, S, n):
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from qwen3_omni_neuron.kernels.kv_scatter import kv_scatter_test

    f8 = torch.float8_e4m3fn
    g = torch.Generator().manual_seed(S)
    k_raw = (torch.randn(S, NKV, D, generator=g) * 3).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
    ang = torch.rand(S, D // 2, generator=g) * 50
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos(), emb.sin()
    v8 = (torch.randn(S, NKV, D, generator=g) * 4).to(f8)
    blocks = torch.randperm(POOL - 1, generator=g)[: -(-S // BLOCK)] + 1
    blk = torch.zeros(S, dtype=torch.int64)
    off = torch.zeros(S, dtype=torch.int64)
    p = torch.arange(n)
    blk[:n], off[:n] = blocks[p // BLOCK], p % BLOCK
    kvi = torch.arange(NKV)

    k8 = _ref_k(k_raw, w, cos, sin).clamp(-FP8_MAX, FP8_MAX).to(f8)
    kc_r = torch.zeros(POOL, NKV, BLOCK // 2, D, 2, dtype=f8)
    vc_r = torch.zeros(POOL, NKV, BLOCK, D, dtype=f8)
    vc_r.index_put_((blk[:, None], kvi[None, :], off[:, None]), v8)
    pairs = torch.stack((k8[0::2], k8[1::2]), dim=-1)
    kc_r.index_put_((blk[0::2, None], kvi[None, :], (off[0::2] // 2)[:, None]), pairs)

    k_idx = (blk[0::2, None] * NKV + kvi) * (BLOCK // 2) + (off[0::2] // 2)[:, None]
    v_idx = kvi[:, None] + blk[0::BLOCK][None, :] * NKV
    ko, vo = wrap_nki(kv_scatter_test)[2](
        k_cache=torch.zeros_like(kc_r).view(-1, 2 * D),
        v_cache=torch.zeros_like(vc_r).view(-1, BLOCK * D),
        k_raw=k_raw.reshape(S, NKV * D),
        k_w=w.view(1, D),
        cos=cos.contiguous(),
        sin=sin.contiguous(),
        k_idx=k_idx.to(torch.int32).contiguous(),
        v8=v8.reshape(S, NKV * D),
        v_idx=v_idx.to(torch.int32).reshape(-1, 1).contiguous(),
        n_kv=NKV,
        eps=EPS,
        fp8_max=FP8_MAX,
    )
    # Compare the prompt positions: V writes whole blocks, so the tail of the last block
    # (future positions) and scratch block 0 hold padding rows.
    ko, vo = ko.view_as(kc_r), vo.view_as(vc_r)
    pb, po = blk[0:n:2], off[0:n:2] // 2
    got, want = ko[pb, :, po].float(), kc_r[pb, :, po].float()
    # FP8 of a bf16 value computed in a different fp32 order: at most one FP8 step apart.
    step = want.abs().clamp(min=2**-6) * 2**-3
    assert ((got - want).abs() <= step * 1.01).all()
    assert (got == want).float().mean() > 0.99
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    assert torch.equal(u8(vo[blk[:n], :, off[:n]]), u8(vc_r[blk[:n], :, off[:n]]))
