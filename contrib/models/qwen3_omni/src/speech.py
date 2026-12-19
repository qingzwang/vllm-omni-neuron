# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni speech path on Neuron: talker -> code predictor -> code2wav.

The three speech models run inside the thinker's vLLM worker processes, on the
same 4 logical cores (a NeuronCore belongs to one process, so vllm-omni's
one-process-per-stage layout cannot share the chip). The engine drives them
with ``collective_rpc`` (see ``install_worker_methods``); every rank runs the
same loop in lockstep because the talker's expert-parallel all-reduce spans all
of them.

Parallel layout per rank (TP4 == EP4 group of the thinker):

* talker (20 layers, H=1024): attention *replicated* (16 q / 2 kv heads, ~9 MB
  of weights per layer, so a TP all-reduce would cost more than it saves),
  128 routed experts split EP4 (32 per rank, top-6), shared expert split TP4
  over its intermediate dim and folded into the same partial sum. One
  all-reduce per layer. All 20 layers run in one NKI kernel
  (``thinker_decode_megakernel`` in talker configuration).
* code predictor (5 dense layers): fully replicated, no communication; also
  one NKI kernel per step.
* code2wav: HF ``Qwen3OmniMoeCode2Wav`` compiled for Neuron, run on every rank
  (rank 0's waveform is returned).

Host work per step is sampling and assembling the next input from embedding
rows (a few KB). Greedy decoding (or one shared seed) keeps the ranks in
agreement without exchanging tokens.

Reference semantics: HF ``Qwen3OmniMoeForConditionalGeneration.generate``
(``_get_talker_user_parts`` / ``_get_talker_assistant_parts``, talker
``prepare_inputs_for_generation``).
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

P = 128


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------


class _Checkpoint:
    def __init__(self, path: str):
        from safetensors import safe_open

        self.path = path
        self.index = json.load(open(os.path.join(path, "model.safetensors.index.json")))[
            "weight_map"
        ]
        self._open = safe_open
        self._handles = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.index[name]
        if f not in self._handles:
            self._handles[f] = self._open(os.path.join(self.path, f), "pt")
        return self._handles[f].get_tensor(name)

    def prefix(self, prefix: str) -> dict:
        return {k[len(prefix) :]: self.get(k) for k in self.index if k.startswith(prefix)}


def _rope_theta(c) -> float:
    theta = getattr(c, "rope_theta", None)
    if theta is None:
        theta = (getattr(c, "rope_parameters", None) or {}).get("rope_theta", 1e6)
    return float(theta)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """HF Qwen RMSNorm: normalize in fp32, cast back, scale."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


# ---------------------------------------------------------------------------
# Device graphs
# ---------------------------------------------------------------------------


class _DecoderStack(nn.Module):
    """L decoder layers in one NKI megakernel + final norm + head.

    KV caches are either flat per sequence (``[batch, n_kv, s_max, d]``, written at
    each sequence's start position) or a paged pool (``pool_blocks`` blocks of
    ``block`` tokens, ``[pool_blocks, n_kv, block, d]``) read through a block table.
    The paged form serves several talker sessions at once and lets the context
    length (the table width) be bucketed.

    ``kv_fp8`` (paged only): the pool is e4m3 with K in the packed layout
    ``[pool_blocks, n_kv, block / 2, d, 2]`` (two consecutive positions per [d, 2] pair, as
    the thinker's FP8 cache) and unit kernel scales. e4m3 holds +-240; the HF talker's
    largest |K| (after k_norm) is 260 and its |V| at most 1.75, so K is stored at x1/2
    (k_norm gamma x 1/2, softmax scale x 2) and V at x64 (the V columns of W_qkv x 64,
    W_out / 64). Powers of two: exact in bf16, the same function in every graph.
    """

    FP8_K_SCALE = 0.5
    FP8_V_SCALE = 64.0

    def __init__(
        self,
        layers: dict,
        norm_w,
        head_w,
        *,
        H,
        n_q,
        n_kv,
        s_max,
        eps,
        rope_theta,
        top_k,
        ep_offset,
        replica,
        attn_ar,
        mlp_ar,
        dev,
        batch: int = 1,
        pool_blocks: int = 0,
        block: int = 32,
        kv_fp8: bool = False,
    ):
        super().__init__()
        assert not kv_fp8 or (pool_blocks > 0 and block % 2 == 0), "FP8 KV needs a paged pool"
        self.kv_fp8 = kv_fp8
        d = 128
        if kv_fp8:  # fold the K / V storage scales into the weights (see the class docstring)
            vs, ks = self.FP8_V_SCALE, self.FP8_K_SCALE
            nv = n_kv * d
            layers = dict(layers)
            layers["W_qkv"] = [
                torch.cat([w[:, :-nv], w[:, -nv:] * vs], 1).contiguous() for w in layers["W_qkv"]
            ]
            layers["W_out"] = [(w / vs).contiguous() for w in layers["W_out"]]
            layers["k_norm"] = [(w * ks).contiguous() for w in layers["k_norm"]]
        self.L = len(layers["ln1_gamma"])
        self.H, self.n_q, self.n_kv, self.eps, self.top_k = H, n_q, n_kv, eps, top_k
        self.replica, self.attn_ar, self.mlp_ar = replica, attn_ar, mlp_ar
        self.names = [n for n, v in layers.items() if v]
        for n in self.names:
            for li, t in enumerate(layers[n]):
                self.register_buffer(f"{n}_{li}", t.to(dev), persistent=False)
        self.paged, self.block = pool_blocks > 0, block
        shape = (pool_blocks, n_kv, block, d) if self.paged else (batch, n_kv, s_max, d)
        k_shape = (pool_blocks, n_kv, block // 2, d, 2) if kv_fp8 else shape
        kv_dt = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
        for li in range(self.L):
            for kv, shp in (("K_cache", k_shape), ("V_cache", shape)):
                self.register_buffer(
                    f"{kv}_{li}", torch.zeros(*shp, dtype=kv_dt, device=dev), persistent=False
                )
        self.names += ["K_cache", "V_cache"]
        self.register_buffer("norm_w", norm_w.to(dev), persistent=False)
        if head_w is not None:
            self.register_buffer("head_w", head_w.to(dev), persistent=False)
        inv = 1.0 / (rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.register_buffer("inv_freq", inv.to(dev), persistent=False)
        self.register_buffer("ep_offset", ep_offset.to(dev), persistent=False)
        self.scale = d**-0.5 / (self.FP8_K_SCALE if kv_fp8 else 1.0)
        if kv_fp8:
            self.register_buffer(
                "kv_unit", torch.ones(1, 1, dtype=torch.float32, device=dev), persistent=False
            )

    def write_kv(self, li: int, blk, off, k, v, k_raw=None, cos=None, sin=None):
        """Prefill K / V rows [S, n_kv, d] (bf16) into layer ``li``'s pool at (blk, off) [S].

        FP8 pools take ``k_raw`` (K before its RMSNorm) and ``cos`` / ``sin`` [S, 1, d]
        instead of ``k``: the kernel applies the norm, rope and FP8 cast itself (fed the
        finished K, the compiler laid out the norm badly). Returns None, or (FP8) a
        [1, 1, d] zero row the caller adds to q: it keeps the in-place write live and
        orders later reads of the pool after it. FP8: row 0 must sit at a block start and
        S be a multiple of the block (V writes whole blocks); positions past the prompt in
        its last block are future positions, which decode writes before any read. Padding
        rows point at scratch block 0."""
        kc, vc = getattr(self, f"K_cache_{li}"), getattr(self, f"V_cache_{li}")
        kvi = torch.arange(self.n_kv, device=v.device)
        if not self.kv_fp8:
            kc.index_put_((blk[:, None], kvi[None, :], off[:, None]), k)
            vc.index_put_((blk[:, None], kvi[None, :], off[:, None]), v)
            return None
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from qwen3_omni_neuron.kernels.kv_scatter import kv_scatter
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        S, n, d = v.shape
        B = self.block
        v8 = v.clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(vc.dtype)
        k_idx = (blk[0::2, None] * n + kvi[None, :]) * (B // 2) + (off[0::2] // 2)[:, None]
        v_idx = kvi[:, None] + blk[0::B][None, :] * n  # [n, S/B]: cache row of (head, block)
        dep = wrap_nki(kv_scatter)[get_logical_nc_config()](
            k_cache=kc.view(-1, 2 * d),
            v_cache=vc.view(-1, B * d),
            k_raw=k_raw.reshape(S, n * d),
            k_w=getattr(self, f"k_norm_{li}").view(1, d),
            cos=cos.reshape(S, d).float().contiguous(),
            sin=sin.reshape(S, d).float().contiguous(),
            k_idx=k_idx.to(torch.int32).contiguous(),
            v8=v8.reshape(S, n * d),
            v_idx=v_idx.to(torch.int32).reshape(-1, 1).contiguous(),
            n_kv=n,
            eps=float(self.eps),
            fp8_max=float(FP8_CLAMP_MAX),
        )
        dep = dep[0] if isinstance(dep, (tuple, list)) else dep  # single output: may be a 1-tuple
        return dep.view(1, 1, d)

    def attn_view(self, li: int):
        """Layer ``li``'s pool as one kv head of ``pool_blocks * n_kv`` blocks (block b of head h
        = row b * n_kv + h, a free reshape) for the segmented-prefill kernel: (K, V)."""
        kc, vc = getattr(self, f"K_cache_{li}"), getattr(self, f"V_cache_{li}")
        return kc.view(-1, 1, *kc.shape[2:]), vc.view(-1, 1, *vc.shape[2:])

    def forward(self, x, pos, head_w=None, table=None, slots=None, rope_pos=None):
        """x [B, S, H] bf16, pos [B, S] int32 -> (logits [B*S, V] fp32, normed hidden [B*S, H] bf16).

        Paged: ``table`` [B, nb] int32 base block ids, ``slots`` [B, S] int32 flat write slots
        (``block_id * block + offset``); the context is the first ``nb * block`` positions.
        ``rope_pos`` [B, S] (default ``pos``) rotates q / k; ``pos`` (the cache position)
        drives the kernel's causal mask.
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from qwen3_omni_neuron.kernels.thinker_decode_megakernel import (
            KERNEL_SRC_TAG,
            layer_kwargs,
            qwen3_omni_thinker_decode,
        )
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        B, S = x.shape[0], x.shape[1]
        posf = pos.to(torch.float32)
        rpf = posf if rope_pos is None else rope_pos.to(torch.float32)
        ang = self.inv_freq[:, None, None] * rpf[None]  # [d/2, B, S]
        cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
        triu = torch.triu(torch.ones(S, S, dtype=torch.float32, device=x.device))
        mask = triu[:, None, None, :].expand(S, B, self.n_q, S).contiguous()
        per_layer = {n: [getattr(self, f"{n}_{li}") for li in range(self.L)] for n in self.names}
        if self.paged:
            from vllm_neuron.functional.attention.attention_decode import _to_kernel_kv_mapping

            abt, upd = _to_kernel_kv_mapping(
                table, slots, per_layer["V_cache"][0], update_cache=True
            )
            upd = upd.to(torch.uint32)
        else:
            # Flat caches are passed whole (the kernel writes them in place): B must match.
            assert B == per_layer["K_cache"][0].shape[0], (B, per_layer["K_cache"][0].shape)
            abt, upd = None, pos[:, :1].to(torch.uint32)
        fp8_kw = (
            {"fp8_packed": True, "k_scale": self.kv_unit, "v_scale": self.kv_unit}
            if self.kv_fp8
            else {}
        )
        out, _ = wrap_nki(qwen3_omni_thinker_decode)[get_logical_nc_config()](
            X=x,
            cos=cos,
            sin=sin,
            active_blocks_table=abt,
            attention_mask=mask,
            pos_ids=posf,
            kv_cache_update_idx=upd,
            ep_offset=self.ep_offset,
            replica_mesh=self.replica,
            eps=float(self.eps),
            softmax_scale=float(self.scale),
            top_k=int(self.top_k),
            aux_layer=0,
            attn_ar=int(self.attn_ar),
            mlp_ar=int(self.mlp_ar),
            src_tag=KERNEL_SRC_TAG,
            **fp8_kw,
            **layer_kwargs(per_layer),
        )
        h = _rms_norm(out.view(B * S, self.H), self.norm_w, self.eps)
        w = self.head_w if head_w is None else head_w
        logits = torch.matmul(h, w.t()).float()
        return logits, h


def _pick_rows(lg, inv_t, top_p, noise, top_k: int):
    """Batched HF warpers (temperature -> top-k -> top-p) + Gumbel-max, lowest-index ties.

    lg / noise [B, N] fp32; inv_t / top_p [B] -> codes [B] int32. Zero noise = greedy.
    """
    z = lg * inv_t[:, None]
    vals, _ = torch.topk(z, top_k, dim=-1)  # descending
    p = torch.softmax(vals, -1)
    before = torch.cumsum(p, -1) - p  # mass of the strictly better tokens
    keep = before < top_p[:, None]  # the best token is always kept
    thr = torch.min(
        torch.where(keep, vals, torch.full_like(vals, float("inf"))), -1, keepdim=True
    ).values
    z = torch.where(z >= thr, z, torch.full_like(z, -float("inf"))) + noise
    # Lowest index among the maxima, as torch/HF argmax on CPU: the logits come out of a
    # bf16 matmul, so exact ties are common and the device argmax may break them otherwise.
    n = z.shape[-1]
    ar = torch.arange(n, dtype=torch.int32, device=z.device)[None].expand_as(z)
    hit = torch.where(z == torch.max(z, -1, keepdim=True).values, ar, torch.full_like(ar, n))
    return torch.min(hit, -1).values


class _SessionState(nn.Module):
    """Device rows of per-session talker state, indexed by session slot (last row = padding)."""

    def __init__(self, n_slots: int, vocab: int, H: int, dev):
        super().__init__()
        n = n_slots + 1
        self.register_buffer(
            "logits", torch.zeros(n, vocab, dtype=torch.float32, device=dev), persistent=False
        )
        self.register_buffer(
            "h", torch.zeros(n, H, dtype=torch.bfloat16, device=dev), persistent=False
        )
        self.register_buffer(
            "hist", torch.zeros(n, vocab, dtype=torch.float32, device=dev), persistent=False
        )
        self.pad_row = n_slots


class _CodeGraph(nn.Module):
    """CB0 from the talker state + 15 code-predictor steps, for B sessions at once.

    Reads each session's talker logits / hidden from ``state`` rows, applies the
    special-codec suppression and the repetition penalty over the session's CB0
    history (``state.hist``), and picks every code with ``_pick_rows`` (Gumbel
    noise from the host; zeros = greedy). Returns the 16 codes and the sum of
    their embeddings (the next talker input minus the text row).
    """

    TOP_K = 50

    def __init__(
        self,
        cp: "_DecoderStack",
        state: _SessionState,
        codec_emb,
        cp_emb,
        cp_heads,
        vocab: int,
        eos: int,
        rep_penalty: float,
        dev,
    ):
        super().__init__()
        self.cp, self.state = cp, state
        self.register_buffer("codec_emb", codec_emb.to(dev), persistent=False)  # [V, H]
        self.register_buffer(
            "cp_emb", torch.stack(cp_emb).to(dev), persistent=False
        )  # [15, 2048, H]
        self.register_buffer(
            "cp_heads", torch.stack(cp_heads).to(dev), persistent=False
        )  # [15, 2048, H]
        keep = torch.zeros(vocab, dtype=torch.float32)
        keep[vocab - 1024 :] = -1e30
        keep[eos] = 0.0
        self.register_buffer("suppress", keep.to(dev), persistent=False)
        self.n_cp = len(cp_emb)
        self.rep = float(rep_penalty)

    def forward(self, rows, noise0, noise_c, sp):
        """rows [B] int32 session slots, noise0 [B, V], noise_c [B, 15, 2048] fp32,
        sp [B, 4] = (1/T talker, top_p talker, 1/T code predictor, top_p code predictor)
        -> codes [B, 16] int32, embedding sum [B, H] fp32."""
        B = rows.shape[0]
        lg = torch.index_select(self.state.logits, 0, rows) + self.suppress
        hist = torch.index_select(self.state.hist, 0, rows)
        pen = torch.where(lg > 0, lg / self.rep, lg * self.rep)
        lg = torch.where(hist > 0, pen, lg)
        c0 = _pick_rows(lg, sp[:, 0], sp[:, 1], noise0, self.TOP_K)
        self.state.hist.index_put_((rows, c0), torch.ones(B, dtype=torch.float32, device=lg.device))
        h = torch.index_select(self.state.h, 0, rows)  # [B, H]
        e0 = torch.index_select(self.codec_emb, 0, c0)  # [B, H]
        x = torch.stack([h, e0], 1)  # [B, 2, H]
        codes, acc = [c0], e0.float()
        for g in range(self.n_cp):
            p = (
                torch.arange(2, dtype=torch.int32, device=lg.device)
                if g == 0
                else torch.full((1,), g + 1, dtype=torch.int32, device=lg.device)
            )
            p = p[None].expand(B, -1).contiguous()
            lg_c, _ = self.cp(x, p, self.cp_heads[g])  # [B * S, 2048]
            lg_c = lg_c.view(B, -1, lg_c.shape[-1])[:, -1]
            code = _pick_rows(lg_c, sp[:, 2], sp[:, 3], noise_c[:, g], self.TOP_K)
            codes.append(code)
            e = torch.index_select(self.cp_emb[g], 0, code)
            acc = acc + e.float()
            x = e.view(B, 1, -1)
        return torch.stack(codes, 1).to(torch.int32), acc


class _TalkerStep(nn.Module):
    """One talker step on the paged pool for B sessions; writes their state rows.

    Prefill chunks (S <= 4 tokens, one session) and decode frames (S = 1, B
    sessions) both come here; the new logits / hidden of each session's last
    token land in ``state`` rows for the next ``_CodeGraph`` call.
    """

    def __init__(self, talker: "_DecoderStack", state: _SessionState):
        super().__init__()
        self.talker, self.state = talker, state

    def forward(self, x, pos, table, slots, rows, text=None, delta=None):
        """x [B, S, H]: prefill rows (bf16), or with ``text`` [B, H] the frame's code-embedding
        sum (fp32, from ``_CodeGraph``) to which the text row is added in fp32 as in HF.
        pos / slots [B, S] int32, table [B, nb] int32, rows [B] int32, ``delta`` [B, 1] f32
        M-RoPE offset of each session (rotary position = pos + delta; 0 without image / video)."""
        B, S = rows.shape[0], x.shape[1]
        if text is not None:  # x = code-embedding sums of a CP_BATCH-row code step: keep our B rows
            x = x[:B].float() + text.float().view(B, 1, -1)
        rp = None if delta is None else pos.to(torch.float32) + delta
        logits, h = self.talker(x.to(torch.bfloat16), pos, table=table, slots=slots, rope_pos=rp)
        self.state.logits.index_copy_(0, rows, logits.view(B, S, -1)[:, -1])
        self.state.h.index_copy_(0, rows, h.view(B, S, -1)[:, -1])
        return rows


class _FrameGraph(nn.Module):
    """One whole frame for B sessions in one graph: CB0 + 15 code-predictor codes
    (``_CodeGraph`` at batch B), then the talker step on their code-embedding sums."""

    def __init__(self, code: _CodeGraph, step: _TalkerStep):
        super().__init__()
        self.code, self.step = code, step

    def forward(self, rows, noise0, noise_c, sp, text, pos, table, slots, delta):
        codes, acc = self.code(rows, noise0, noise_c, sp)
        self.step(acc.view(acc.shape[0], 1, -1), pos, table, slots, rows, text=text, delta=delta)
        return codes


class _TalkerPrefill(nn.Module):
    """Whole-prompt talker prefill in one graph (context encoding, plain torch ops).

    The talker is small (H 1024, 20 layers, 384-wide experts), so a prompt of S <= 512
    rows is cheaper as dense compute than as S/4 token-gen kernel launches: attention
    is replicated per rank (causal over the prompt, which starts at position 0), every
    rank evaluates all of its local experts on all rows weighted by the (full) router's
    top-k probabilities, plus its TP slice of the shared expert; one all-reduce per
    layer sums the MLP partials as in the decode kernel. K/V land in the session's
    paged blocks for the decode kernel; the last real row's logits / hidden go to the
    session's state row.
    """

    def __init__(
        self,
        talker: "_DecoderStack",
        state: "_SessionState",
        *,
        n_experts: int,
        e0: int,
        rope_theta: float,
        all_reduce=None,
    ):
        super().__init__()
        self.t, self.state = talker, state
        self.E, self.e0 = n_experts, e0
        self.all_reduce = all_reduce
        d = 128
        inv = 1.0 / (rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.register_buffer("inv_freq_cte", inv.to(talker.inv_freq.device), persistent=False)

    @staticmethod
    def _rot(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], -1)

    def forward(self, x, pos, n_real, blk, off, row):
        """x [S, H] bf16 (rows >= n_real are padding), pos [S, d/2] f32 rotary position of
        every frequency (M-RoPE axis selected on the host), n_real [1] int64, blk / off [S]
        int64 write slots (padding -> scratch block 0), row [1] int32 -> row."""
        t = self.t
        S, H = x.shape
        nq, nkv, d = t.n_q, t.n_kv, 128
        fr = pos * self.inv_freq_cte[None]
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]  # [S, 1, d]
        causal = torch.triu(torch.full((S, S), float("-inf"), device=x.device), 1)
        for li in range(t.L):
            g = lambda n: getattr(t, f"{n}_{li}")  # noqa: E731
            hs = _rms_norm(x, g("ln1_gamma").view(-1), t.eps)
            qkv = torch.matmul(hs, g("W_qkv"))
            q = qkv[:, : nq * d].view(S, nq, d)
            k_raw = qkv[:, nq * d : (nq + nkv) * d].view(S, nkv, d)
            v = qkv[:, (nq + nkv) * d :].view(S, nkv, d)
            q = _rms_norm(q, g("q_norm").view(-1), t.eps)
            k = _rms_norm(k_raw, g("k_norm").view(-1), t.eps)
            q = (q.float() * cos + self._rot(q.float()) * sin).to(x.dtype)
            k = (k.float() * cos + self._rot(k.float()) * sin).to(x.dtype)
            dep = t.write_kv(li, blk, off, k, v, k_raw, cos, sin)
            if dep is not None:
                q = q + dep.to(q.dtype)
            rep = nq // nkv
            kq = k.repeat_interleave(rep, 1).transpose(0, 1)  # [nq, S, d]
            vq = v.repeat_interleave(rep, 1).transpose(0, 1)
            sc = (
                torch.matmul(q.transpose(0, 1).float(), kq.float().transpose(1, 2)) * t.scale
                + causal
            )
            a = torch.matmul(torch.softmax(sc, -1).to(x.dtype), vq)  # [nq, S, d]
            x = x + torch.matmul(a.transpose(0, 1).reshape(S, nq * d), g("W_out"))
            h2 = _rms_norm(x, g("ln2_gamma").view(-1).to(x.dtype), t.eps)
            # routed experts: full router, local experts only
            probs = torch.softmax(torch.matmul(h2, g("router_w")).float(), -1)
            tv, ti = torch.topk(probs, t.top_k, -1)
            tv = tv / tv.sum(-1, keepdim=True)
            w = torch.zeros(S, self.E, device=x.device, dtype=torch.float32).scatter(1, ti, tv)
            gu = g("expert_gate_up")  # [EL, H, 2, I]
            EL = gu.shape[0]
            wl = w[:, self.e0 : self.e0 + EL].to(x.dtype)  # [S, EL]
            gate = torch.einsum("sh,ehi->esi", h2, gu[:, :, 0])
            up = torch.einsum("sh,ehi->esi", h2, gu[:, :, 1])
            act = torch.nn.functional.silu(gate) * up
            act = act * wl.t()[:, :, None]
            moe = torch.einsum("esi,eih->sh", act, g("expert_down"))
            # shared expert (this rank's TP slice), sigmoid-gated
            sgu = g("shared_gate_up")  # [H, 2, Isr]
            sh = torch.nn.functional.silu(torch.matmul(h2, sgu[:, 0])) * torch.matmul(h2, sgu[:, 1])
            sh = torch.matmul(sh, g("shared_down")) * torch.sigmoid(
                torch.matmul(h2, g("shared_gate_w"))
            )
            mlp = moe + sh
            if self.all_reduce is not None:
                mlp = self.all_reduce(mlp)
            x = x + mlp
        last = torch.index_select(x, 0, n_real - 1)  # [1, H]
        hn = _rms_norm(last, t.norm_w, t.eps)
        logits = torch.matmul(hn, t.head_w.t()).float()
        self.state.logits.index_copy_(0, row, logits)
        self.state.h.index_copy_(0, row, hn)
        return row


class _TalkerChunkPrefill(nn.Module):
    """Talker prefill of one ``C``-row chunk of a long prompt (rows ``[prior, prior + C)``).

    Long multimodal prompts (image / video rows, up to the thinker's 32k context) would cost
    S^2 dense attention and every local expert on every row in ``_TalkerPrefill``. Here the
    chunk's K/V (all heads: every rank keeps a full replica of the paged cache for the
    decode kernel) are written to the session's blocks first, then the segmented-prefill
    attention kernel attends each row to the prior blocks plus the causal part of the chunk,
    all read from the cache. Attention is head-sharded: rank r computes q heads
    [r * nq / W, (r + 1) * nq / W), which share kv head r * n_kv / W; the cache is viewed as
    [blocks * n_kv, 1, block, d] (block b of head h = row b * n_kv + h, a free reshape) so the
    kernel sees one kv head. Its o_proj slice is summed by an all-reduce. The routed experts
    run sparsely (``routed_moe``: the thinker's prefill MoE kernel with bf16 weights, 128-row
    expert blocks, only the routed blocks computed); a second all-reduce per layer
    sums this rank's local experts and shared-expert slice, as in ``_TalkerPrefill``. The last real row's
    logits / hidden go to the session's state row (the final chunk's call leaves them).
    """

    MOE_ROWS = 2048  # routed_moe rows per call: 2 x 2048 beats 1 x 4096 (1.07 vs 1.4 ms per layer)

    def __init__(
        self,
        talker: "_DecoderStack",
        state: "_SessionState",
        *,
        n_experts: int,
        e0: int,
        rope_theta: float,
        all_reduce=None,
        rank: int = 0,
        world: int = 1,
    ):
        super().__init__()
        self.t, self.state = talker, state
        self.E, self.e0 = n_experts, e0
        assert talker.n_q % world == 0 and world % talker.n_kv == 0, (talker.n_q, talker.n_kv)
        self.rank, self.world = rank, world
        self.all_reduce = all_reduce
        d = 128
        nq, nkv = talker.n_q, talker.n_kv
        self.nqr = nq // world  # this rank's q heads, all on kv head h
        q0, h = rank * self.nqr, rank * nkv // world
        # rank-dependent slices live in buffers (not in the graph): one NEFF for every rank
        dev0 = talker.inv_freq.device
        for li in range(talker.L):  # sliced on the host (device tensors: no strided copies)
            w = getattr(talker, f"W_qkv_{li}").cpu()
            wo = getattr(talker, f"W_out_{li}").cpu()
            for name, t_ in (
                ("wq", w[:, q0 * d : (q0 + self.nqr) * d]),
                ("wkv", w[:, nq * d :]),
                ("wo", wo[q0 * d : (q0 + self.nqr) * d]),
            ):
                self.register_buffer(f"{name}_{li}", t_.contiguous().to(dev0), persistent=False)
        self.register_buffer(
            "kv_head", torch.tensor([h], dtype=torch.int32, device=dev0), persistent=False
        )
        inv = 1.0 / (rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.register_buffer("inv_freq_chunk", inv.to(talker.inv_freq.device), persistent=False)
        EL, H, _, I = talker.expert_gate_up_0.shape  # noqa: E741
        self.register_buffer(
            "local_e", torch.arange(e0, e0 + EL, device=talker.inv_freq.device), persistent=False
        )
        dev = talker.inv_freq.device
        # bf16 expert weights: unit dequant scales for the W8A16 kernel
        self.register_buffer("gu_unit", torch.ones(EL, 1, 2 * I, device=dev), persistent=False)
        self.register_buffer("d_unit", torch.ones(EL, 1, H, device=dev), persistent=False)

    def forward(self, x, pos, blk, off, table, prior, last, row):
        """x [C, H] bf16 (rows >= the real count are padding), pos [C, d/2] f32 rotary position
        of every frequency (M-RoPE axis selected on the host),
        blk / off [C] int64 write slots (padding -> scratch block 0), table [1, nb] int32 the
        session's blocks covering [0, prior + C), prior [1] int32 (multiple of the block
        size), last [1] int64 index of the last real row, row [1] int32 -> row."""
        from vllm_neuron import functional as NF

        from .kernels.moe_prefill import routed_moe

        t = self.t
        C, H = x.shape
        nkv, d = t.n_kv, 128
        fr = pos * self.inv_freq_chunk[None]
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]  # [C, 1, d]
        prior_1 = prior.reshape(1, 1)
        nqr = self.nqr
        table_h = table * nkv + self.kv_head
        real = torch.arange(C, device=x.device) <= last  # padding rows get no expert slots
        for li in range(t.L):
            g = lambda n: getattr(t, f"{n}_{li}")  # noqa: E731
            hs = _rms_norm(x, g("ln1_gamma").view(-1), t.eps)
            q = torch.matmul(hs, getattr(self, f"wq_{li}")).view(C, nqr, d)
            kv = torch.matmul(hs, getattr(self, f"wkv_{li}"))
            k_raw = kv[:, : nkv * d].view(C, nkv, d)
            v = kv[:, nkv * d :].view(C, nkv, d)
            q = _rms_norm(q, g("q_norm").view(-1), t.eps)
            k = _rms_norm(k_raw, g("k_norm").view(-1), t.eps)
            q = (q.float() * cos + _TalkerPrefill._rot(q.float()) * sin).to(x.dtype)
            k = (k.float() * cos + _TalkerPrefill._rot(k.float()) * sin).to(x.dtype)
            dep = t.write_kv(li, blk, off, k, v, k_raw, cos, sin)
            if dep is not None:
                q = q + dep.to(q.dtype)
            kc, vc = t.attn_view(li)
            fp8 = {"fp8_packed": True, "allow_vector_exp": False} if t.kv_fp8 else {}
            a = NF.segmented_attention(
                q.transpose(0, 1).contiguous(),  # [nqr, C, d]
                k_cache=kc,
                v_cache=vc,
                block_tables=table_h,
                prior_tokens=prior_1,
                block_size=t.block,
                kv_segment_size=C,
                scale=t.scale,
                tp_q=True,
                tp_out=False,
                **fp8,
            )  # [nqr, C, d]
            o = torch.matmul(a.transpose(0, 1).reshape(C, nqr * d), getattr(self, f"wo_{li}"))
            if self.all_reduce is not None:
                o = self.all_reduce(o)
            x = x + o
            h2 = _rms_norm(x, g("ln2_gamma").view(-1).to(x.dtype), t.eps)
            # routed experts: full router, this rank's experts only, sparse blocks
            probs = torch.softmax(torch.matmul(h2, g("router_w")).float(), -1)
            tv, ti = torch.topk(probs, t.top_k, -1)
            tv = tv / tv.sum(-1, keepdim=True)
            w = torch.zeros(C, self.E, device=x.device, dtype=torch.float32).scatter(1, ti, tv)
            gu = g("expert_gate_up")  # [EL, H, 2, I]
            aff = torch.index_select(w, 1, self.local_e)
            M = min(C, self.MOE_ROWS)  # the kernel is fastest per row at <= 2048 rows
            moe = torch.cat(
                [
                    routed_moe(
                        h2[m : m + M],
                        aff[m : m + M],
                        gu,
                        g("expert_down"),
                        self.gu_unit,
                        self.d_unit,
                        t.top_k,
                        real[m : m + M],
                        unit_scale=True,
                    )
                    for m in range(0, C, M)
                ]
            )
            sgu = g("shared_gate_up")  # [H, 2, Isr]
            sh = torch.nn.functional.silu(torch.matmul(h2, sgu[:, 0])) * torch.matmul(h2, sgu[:, 1])
            sh = torch.matmul(sh, g("shared_down")) * torch.sigmoid(
                torch.matmul(h2, g("shared_gate_w"))
            )
            mlp = moe.to(x.dtype) + sh
            if self.all_reduce is not None:
                mlp = self.all_reduce(mlp)
            x = x + mlp
        hn = _rms_norm(torch.index_select(x, 0, last), t.norm_w, t.eps)
        logits = torch.matmul(hn, t.head_w.t()).float()
        self.state.logits.index_copy_(0, row, logits)
        self.state.h.index_copy_(0, row, hn)
        return row


class _StateIO(nn.Module):
    """Read one session's talker state row, or clear its repetition history (``reset=True``)."""

    def __init__(self, state: _SessionState):
        super().__init__()
        self.state = state

    def forward(self, rows, reset: bool = False):
        if reset:
            self.state.hist.index_fill_(0, rows, 0.0)
            return rows
        return torch.index_select(self.state.logits, 0, rows), torch.index_select(
            self.state.h, 0, rows
        )


class _BlockPool:
    """Free list over the talker's paged KV pool. Block 0 is reserved scratch."""

    def __init__(self, n_blocks: int, block: int):
        self.n_blocks, self.block = n_blocks, block
        self.free_ids = list(range(n_blocks - 1, 0, -1))

    def available(self) -> int:
        return len(self.free_ids) * self.block

    def alloc(self, n_tokens: int) -> list[int]:
        n = -(-n_tokens // self.block)
        if n > len(self.free_ids):
            raise MemoryError(f"talker KV pool: need {n} blocks, {len(self.free_ids)} free")
        return [self.free_ids.pop() for _ in range(n)]

    def free(self, blocks: list[int]) -> None:
        self.free_ids.extend(reversed(blocks))


class _TextProjection(nn.Module):
    """thinker embed_tokens -> talker text_projection (Linear-SiLU-Linear)."""

    def __init__(self, embed, fc1_w, fc1_b, fc2_w, fc2_b, dev):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(embed, freeze=True).to(dev)
        self.fc1 = nn.Linear(fc1_w.shape[1], fc1_w.shape[0]).to(torch.bfloat16)
        self.fc2 = nn.Linear(fc2_w.shape[1], fc2_w.shape[0]).to(torch.bfloat16)
        with torch.no_grad():
            self.fc1.weight.copy_(fc1_w), self.fc1.bias.copy_(fc1_b)
            self.fc2.weight.copy_(fc2_w), self.fc2.bias.copy_(fc2_b)
        self.fc1.to(dev), self.fc2.to(dev)

    def forward(self, ids):
        return self.fc2(torch.nn.functional.silu(self.fc1(self.embed(ids))))


class _ErfGELU(nn.Module):
    """Exact GELU written out with erf. Inside vLLM workers ``torch._C._nn.gelu``
    is not traceable by dynamo, so code2wav's nn.GELU modules are swapped for this."""

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def _swap_gelu(m: nn.Module) -> int:
    n = 0
    for name, child in m.named_children():
        if isinstance(child, nn.GELU):
            assert child.approximate == "none"
            setattr(m, name, _ErfGELU())
            n += 1
        else:
            n += _swap_gelu(child)
    return n


class _HiddenProjection(nn.Module):
    """talker hidden_projection (Linear-SiLU-Linear) on thinker hidden states."""

    def __init__(self, fc1_w, fc1_b, fc2_w, fc2_b, dev):
        super().__init__()
        self.fc1 = nn.Linear(fc1_w.shape[1], fc1_w.shape[0]).to(torch.bfloat16)
        self.fc2 = nn.Linear(fc2_w.shape[1], fc2_w.shape[0]).to(torch.bfloat16)
        with torch.no_grad():
            self.fc1.weight.copy_(fc1_w), self.fc1.bias.copy_(fc1_b)
            self.fc2.weight.copy_(fc2_w), self.fc2.bias.copy_(fc2_b)
        self.fc1.to(dev), self.fc2.to(dev)

    def forward(self, buf, rows):
        return self.fc2(torch.nn.functional.silu(self.fc1(torch.index_select(buf, 0, rows))))


class _Code2Wav(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, codes):
        return self.m(codes)


def assemble_talker_inputs(
    cfg, codec_emb, prompt_ids, output_ids, text_projection, speaker="ethan", mm_projection=None
):
    """Talker prefill rows [Np, H], per-step trailing text rows, and tts_pad (HF semantics).

    ``text_projection(ids) -> [N, H]`` maps thinker token ids through embed_tokens
    and the talker's text_projection. ``mm_projection(positions) -> [n, H]`` maps
    prompt positions of audio/image/video tokens through the thinker's
    accept_hidden_layer hidden state and the talker's hidden_projection.
    """
    tc = cfg.talker_config
    seq = list(prompt_ids) + list(output_ids)
    fed = seq[:-1]  # the final generated token is never fed back to the thinker
    tts = [cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]
    proj = text_projection(fed + tts)
    tts_bos, tts_eos, tts_pad = proj[-3], proj[-2], proj[-1]
    proj = proj[:-3]
    # user segments (text only for now; multimodal rows use hidden_projection)
    n_prompt = len(prompt_ids)
    starts = [i for i, t in enumerate(prompt_ids) if t == cfg.im_start_token_id]
    tc_ = cfg.thinker_config
    mm_ids = {tc_.audio_token_id, tc_.image_token_id, tc_.video_token_id}
    rows = []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n_prompt
        if s + 1 < n_prompt and prompt_ids[s + 1] == cfg.user_token_id:
            seg = proj[s:e].clone()
            mm_pos = [i for i in range(s, e) if prompt_ids[i] in mm_ids]
            if mm_pos:
                if mm_projection is None:
                    raise ValueError(
                        "multimodal prompt tokens need the thinker hidden-state capture"
                    )
                seg[[i - s for i in mm_pos]] = mm_projection(mm_pos).to(seg.dtype)
            rows.append(seg)
    a0 = max(
        i
        for i in range(n_prompt - 1)
        if prompt_ids[i] == cfg.im_start_token_id and prompt_ids[i + 1] == cfg.assistant_token_id
    )
    A = proj[a0:]
    assert A.shape[0] >= 4, "the thinker must have generated at least one token"
    spk = tc.speaker_id[speaker.lower()]
    codec_rows = codec_emb[
        [
            tc.codec_nothink_id,
            tc.codec_think_bos_id,
            tc.codec_think_eos_id,
            spk,
            tc.codec_pad_id,
            tc.codec_bos_id,
        ]
    ]
    text_part = torch.cat([A[:3], tts_pad.expand(4, -1), tts_bos[None], A[3:4]])
    codec_part = torch.cat([torch.zeros(3, A.shape[1], dtype=A.dtype), codec_rows])
    rows.append(text_part + codec_part)
    return torch.cat(rows), list(A[4:]) + [tts_eos], tts_pad


# The same prefill rows as ``assemble_talker_inputs``, built in pieces. The split deployment
# uses them to prefill the talker while the thinker's prefill chunks run: a user row only
# needs its own prompt token (or its multimodal hidden state), and only the assistant rows
# need the first generated token.


def talker_user_positions(cfg, prompt_ids) -> list[int]:
    """Prompt positions of the talker's user rows, in row order (the user segments)."""
    n = len(prompt_ids)
    starts = [i for i, t in enumerate(prompt_ids) if t == cfg.im_start_token_id]
    out = []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        if s + 1 < n and prompt_ids[s + 1] == cfg.user_token_id:
            out.extend(range(s, e))
    return out


def talker_user_rows(cfg, prompt_ids, positions, text_projection, mm_projection=None):
    """Talker rows [len(positions), H] of user positions (from ``talker_user_positions``)."""
    tc = cfg.thinker_config
    mm_ids = {tc.audio_token_id, tc.image_token_id, tc.video_token_id}
    rows = text_projection([prompt_ids[p] for p in positions]).clone()
    mm = [k for k, p in enumerate(positions) if prompt_ids[p] in mm_ids]
    if mm:
        if mm_projection is None:
            raise ValueError("multimodal prompt tokens need the thinker hidden-state capture")
        rows[mm] = mm_projection([positions[k] for k in mm]).to(rows.dtype)
    return rows


def talker_assistant_rows(cfg, codec_emb, prompt_ids, first_token, text_projection, speaker):
    """The TALKER_ASSISTANT_ROWS assistant rows that end the talker prompt, and tts_pad."""
    tc = cfg.talker_config
    n = len(prompt_ids)
    a0 = max(
        i
        for i in range(n - 1)
        if prompt_ids[i] == cfg.im_start_token_id and prompt_ids[i + 1] == cfg.assistant_token_id
    )
    tts = [cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]
    proj = text_projection(list(prompt_ids[a0:]) + [first_token] + tts)
    tts_bos, tts_pad = proj[-3], proj[-1]
    A = proj[:-3]
    spk = tc.speaker_id[speaker.lower()]
    codec_rows = codec_emb[
        [
            tc.codec_nothink_id,
            tc.codec_think_bos_id,
            tc.codec_think_eos_id,
            spk,
            tc.codec_pad_id,
            tc.codec_bos_id,
        ]
    ]
    text_part = torch.cat([A[:3], tts_pad.expand(4, -1), tts_bos[None], A[3:4]])
    codec_part = torch.cat([torch.zeros(3, A.shape[1], dtype=A.dtype), codec_rows])
    return text_part + codec_part, tts_pad


TALKER_ASSISTANT_ROWS = 9  # assistant rows of the talker prompt (3 text + 4 pad + bos + first text)


def talker_input_ids(cfg, prompt_ids) -> list[int]:
    """Thinker token ids of the talker prompt rows built by ``assemble_talker_inputs``
    (HF ``talker_input_ids``): the user segments' prompt ids, then tts_pad for the
    assistant rows. Only used to place the 3D M-RoPE positions."""
    n = len(prompt_ids)
    starts = [i for i, t in enumerate(prompt_ids) if t == cfg.im_start_token_id]
    ids = []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        if s + 1 < n and prompt_ids[s + 1] == cfg.user_token_id:
            ids.extend(prompt_ids[s:e])
    return ids + [cfg.tts_pad_token_id] * TALKER_ASSISTANT_ROWS


def mm_grids_from_features(mm_features) -> dict | None:
    """Grid metadata of a request's multimodal items (vLLM ``MultiModalFeatureSpec`` list, in
    prompt order) for ``talker_rope_positions``; None without images / videos (the talker
    positions are then sequential). Plain lists, so it can be pickled to a speech server."""
    grids = {"image": [], "video": [], "second_per_grid": [], "audio": []}
    for f in sorted(mm_features or (), key=lambda f: f.mm_position.offset):
        d = f.data
        if f.modality == "image":
            grids["image"].append([int(v) for v in d["image_grid_thw"].data.tolist()])
        elif f.modality == "video":
            grids["video"].append([int(v) for v in d["video_grid_thw"].data.tolist()])
            sp = d.get("second_per_grid_ts")
            grids["second_per_grid"].append(float(sp.data.item()) if sp is not None else 2.0)
        elif f.modality == "audio":
            grids["audio"].append(int(d["audio_feature_lengths"].data.item()))
    return grids if grids["image"] or grids["video"] else None


def talker_rope_positions(cfg, ids: list[int], grids: dict | None):
    """3D M-RoPE positions of the talker prompt -> (positions [3, N] float or None, rope delta).

    Positions (and the delta) are fractional when a video's ``second_per_grid`` is.

    HF's talker computes them with ``get_rope_index`` over ``talker_input_ids`` and the
    request's image / video grids (``generate`` passes ``image_grid_thw``, ``video_grid_thw``,
    ``video_second_per_grid`` and the audio lengths, but not ``use_audio_in_video``); decode
    positions are ``cache position + delta`` on all three axes, delta = max position + 1 - N.
    This calls the same HF function. Without image / video (None grids) positions are
    sequential: (None, 0). HF reads ``audio_config.n_window`` from the talker config, which
    has none (an AttributeError for audio + image / video prompts); the thinker's is used.
    """
    if grids is None:
        return None, 0.0
    import types

    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as M

    base = M.Qwen3OmniMoePreTrainedModelForConditionalGeneration
    tc = cfg.talker_config
    shim = types.SimpleNamespace(
        spatial_merge_size=getattr(tc, "spatial_merge_size", None)
        or cfg.thinker_config.vision_config.spatial_merge_size,
        config=types.SimpleNamespace(
            **{
                k: getattr(tc, k)
                for k in (
                    "image_token_id",
                    "video_token_id",
                    "audio_token_id",
                    "vision_start_token_id",
                    "audio_start_token_id",
                    "position_id_per_seconds",
                )
            },
            audio_config=types.SimpleNamespace(n_window=cfg.thinker_config.audio_config.n_window),
        ),
    )
    shim.get_llm_pos_ids_for_vision = types.MethodType(base.get_llm_pos_ids_for_vision, shim)
    t = lambda v, dt=torch.long: torch.tensor(v, dtype=dt) if v else None  # noqa: E731
    pos, delta = types.MethodType(base.get_rope_index, shim)(
        torch.tensor([ids], dtype=torch.long),
        t(grids["image"]),
        t(grids["video"]),
        torch.ones(1, len(ids), dtype=torch.long),
        False,
        t(grids["audio"]),
        t(grids["second_per_grid"], torch.float32),
    )
    return pos[:, 0].float(), float(delta.item())


def rope_axis_select(tc) -> torch.Tensor:
    """[d/2] axis (0 t, 1 h, 2 w) of each rotary frequency under interleaved M-RoPE (HF
    ``recomposition_frequencies``): frequency j uses h if j % 3 == 1, w if j % 3 == 2, both
    below 3 * section, else t."""
    rs = getattr(tc.text_config, "rope_scaling", None) or {}
    sec = rs.get("mrope_section") or (getattr(tc.text_config, "rope_parameters", None) or {}).get(
        "mrope_section", [24, 20, 20]
    )
    sel = torch.zeros(sum(sec), dtype=torch.long)
    for axis, off in ((1, 1), (2, 2)):
        sel[off : 3 * sec[axis] : 3] = axis
    return sel


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


@dataclass
class SpeechSampling:
    """Talker / code-predictor sampling (defaults: HF ``Qwen3OmniMoeForConditionalGeneration.generate``)."""

    do_sample: bool = True
    temperature: float = 0.9
    top_p: float = 1.0
    cp_temperature: float = 1.0
    cp_top_p: float = 0.8
    seed: int = 0

    def params(self) -> torch.Tensor:
        if not self.do_sample:  # greedy: no warpers, plain argmax
            return torch.ones(4, dtype=torch.float32)
        t, ct = max(self.temperature, 1e-5), max(self.cp_temperature, 1e-5)
        return torch.tensor([1.0 / t, self.top_p, 1.0 / ct, self.cp_top_p], dtype=torch.float32)


class _GumbelSource:
    """Per-request Gumbel noise from a seeded generator: identical on every rank."""

    def __init__(self, sampling: SpeechSampling | None, vocab: int, n_cp: int, cb: int):
        self.on = sampling is not None and sampling.do_sample
        self.shape0, self.shape_c = (vocab,), (n_cp, cb)
        self.rng = np.random.default_rng(sampling.seed if sampling is not None else 0)
        self.zero0 = torch.zeros(self.shape0)
        self.zero_c = torch.zeros(self.shape_c)

    def _g(self, shape):
        u = self.rng.random(shape, dtype=np.float32)
        return torch.from_numpy(-np.log(-np.log(np.clip(u, 1e-10, 1.0 - 1e-7))))

    def next(self):
        if not self.on:
            return self.zero0, self.zero_c
        return self._g(self.shape0), self._g(self.shape_c)


@dataclass
class SpeechResult:
    codes: np.ndarray  # [16, F] int
    wav: np.ndarray | None  # [samples] float32, 24 kHz
    timings: dict = field(default_factory=dict)


class Qwen3OmniSpeechRuntime:
    # talker prefill of prompts > CTE_BUCKETS[-1] rows: chunks of CHUNK_ROWS[0] rows up to that
    # many, else CHUNK_ROWS[-1] (segmented attention re-reads the prior per chunk: 4096-row
    # chunks cost ~0.54 s of attention over a 32k prompt vs 0.73 s with 2048)
    CHUNK_ROWS = (2048, 4096)
    BLOCK = 32  # talker KV block (tokens)
    BATCH_BUCKETS = (1, 4)  # default sessions per talker call (padded up); see batch_buckets
    CP_BATCH = 4  # rows of the step-path code predictor (= the largest batch bucket)
    # code2wav frame buckets. Per-frame cost is flat up to 48 frames and ~2.6x higher from 64 on
    # (trn2: 0.45 ms/frame at 32 / 48, 1.16 at 64, 1.17 at 128), so streaming chunks are sized
    # to fit 48 (SpeechStreamer.CHUNK + LEFT).
    C2W_BUCKETS = (8, 16, 32, 48, 64, 128, 192, 256, 325)
    C2W_WARM = (8, 16, 32, 48)  # the buckets streaming uses (8: the 2-frame first chunk, 5 ms)
    C2W_CHUNK, C2W_LEFT = 300, 25

    def __init__(
        self,
        model_path: str,
        device,
        talker_s_max: int = 69632,
        max_sessions: int = 4,
        pool_tokens: int = 32768,
        ctx_buckets: tuple[int, ...] = (2048, 8192, 32768, 69632),
        batch_buckets: tuple[int, ...] = (1, 4),
        kv_fp8: bool = True,
    ):
        from transformers import AutoConfig
        from vllm.distributed.parallel_state import get_tp_group
        from vllm_neuron import envs

        t0 = time.time()
        self.device = device
        # one fused frame graph per batch bucket; the code predictor's step path runs the largest
        self.BATCH_BUCKETS = tuple(sorted({int(b) for b in batch_buckets}))
        self.CP_BATCH = self.BATCH_BUCKETS[-1]
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.cfg = cfg
        tc = cfg.talker_config
        txt = tc.text_config
        cpc = tc.code_predictor_config
        tp = get_tp_group()
        self.rank, self.world = tp.rank_in_group, tp.world_size
        replica = (tuple(tp.ranks),)
        assert talker_s_max % self.BLOCK == 0
        ck = _Checkpoint(model_path)
        bf = torch.bfloat16

        # ---------------- talker ----------------
        H = txt.hidden_size
        E, EL = txt.num_experts, txt.num_experts // self.world
        e0 = self.rank * EL
        Is = txt.shared_expert_intermediate_size
        Isr = Is // self.world
        isl = slice(self.rank * Isr, (self.rank + 1) * Isr)
        layers = {
            k: []
            for k in (
                "ln1_gamma",
                "W_qkv",
                "q_norm",
                "k_norm",
                "W_out",
                "ln2_gamma",
                "router_w",
                "expert_gate_up",
                "expert_down",
                "shared_gate_up",
                "shared_down",
                "shared_gate_w",
            )
        }
        for li in range(txt.num_hidden_layers):
            p = f"talker.model.layers.{li}."
            g = lambda n: ck.get(p + n).to(bf)  # noqa: E731
            layers["ln1_gamma"].append(g("input_layernorm.weight").view(1, H).contiguous())
            layers["W_qkv"].append(
                torch.cat([g(f"self_attn.{n}_proj.weight").t() for n in "qkv"], 1).contiguous()
            )
            layers["q_norm"].append(g("self_attn.q_norm.weight").view(-1, 1).contiguous())
            layers["k_norm"].append(g("self_attn.k_norm.weight").view(-1, 1).contiguous())
            layers["W_out"].append(g("self_attn.o_proj.weight").t().contiguous())
            layers["ln2_gamma"].append(
                g("post_attention_layernorm.weight").float().view(1, H).contiguous()
            )
            layers["router_w"].append(g("mlp.gate.weight").t().contiguous())
            gu, dn = [], []
            for e in range(e0, e0 + EL):
                q = f"mlp.experts.{e}."
                gu.append(
                    torch.stack([g(q + "gate_proj.weight").t(), g(q + "up_proj.weight").t()], 1)
                )
                dn.append(g(q + "down_proj.weight").t())
            layers["expert_gate_up"].append(torch.stack(gu).contiguous())  # [EL, H, 2, I]
            layers["expert_down"].append(torch.stack(dn).contiguous())  # [EL, I, H]
            sg, su = (
                g("mlp.shared_expert.gate_proj.weight").t(),
                g("mlp.shared_expert.up_proj.weight").t(),
            )
            layers["shared_gate_up"].append(torch.stack([sg[:, isl], su[:, isl]], 1).contiguous())
            layers["shared_down"].append(
                g("mlp.shared_expert.down_proj.weight").t()[isl].contiguous()
            )
            layers["shared_gate_w"].append(g("mlp.shared_expert_gate.weight").t().contiguous())
        ep_off = torch.full((P, 1), float(e0), dtype=torch.float32)
        # Paged KV pool shared by the sessions (block 0 = scratch for batch padding).
        self.pool = _BlockPool(1 + -(-pool_tokens // self.BLOCK), self.BLOCK)
        self.talker = _DecoderStack(
            layers,
            ck.get("talker.model.norm.weight").to(bf),
            ck.get("talker.codec_head.weight").to(bf),
            H=H,
            n_q=txt.num_attention_heads,
            n_kv=txt.num_key_value_heads,
            s_max=talker_s_max,
            eps=txt.rms_norm_eps,
            rope_theta=_rope_theta(txt),
            top_k=txt.num_experts_per_tok,
            ep_offset=ep_off,
            replica=replica,
            attn_ar=0,
            mlp_ar=1,
            dev=device,
            pool_blocks=self.pool.n_blocks,
            block=self.BLOCK,
            kv_fp8=kv_fp8,  # e4m3 paged pool (half the HBM of bf16)
        )
        self.talker_s_max = talker_s_max
        assert max_sessions <= min(self.CP_BATCH, max(self.BATCH_BUCKETS)), max_sessions
        self.max_sessions = max_sessions
        # Context buckets (tokens) = block-table widths; attention cost follows the bucket.
        self.ctx_buckets = tuple(sorted(c for c in ctx_buckets if c <= talker_s_max)) or (
            talker_s_max,
        )
        assert all(c % self.BLOCK == 0 for c in self.ctx_buckets)
        self.codec_emb = ck.get("talker.model.codec_embedding.weight").to(bf)  # host copy [3072, H]
        self.vocab = txt.vocab_size

        # ---------------- code predictor ----------------
        cl = {
            k: []
            for k in (
                "ln1_gamma",
                "W_qkv",
                "q_norm",
                "k_norm",
                "W_out",
                "ln2_gamma",
                "shared_gate_up",
                "shared_down",
            )
        }
        for li in range(cpc.num_hidden_layers):
            p = f"talker.code_predictor.model.layers.{li}."
            g = lambda n: ck.get(p + n).to(bf)  # noqa: E731
            cl["ln1_gamma"].append(g("input_layernorm.weight").view(1, H).contiguous())
            cl["W_qkv"].append(
                torch.cat([g(f"self_attn.{n}_proj.weight").t() for n in "qkv"], 1).contiguous()
            )
            cl["q_norm"].append(g("self_attn.q_norm.weight").view(-1, 1).contiguous())
            cl["k_norm"].append(g("self_attn.k_norm.weight").view(-1, 1).contiguous())
            cl["W_out"].append(g("self_attn.o_proj.weight").t().contiguous())
            cl["ln2_gamma"].append(
                g("post_attention_layernorm.weight").float().view(1, H).contiguous()
            )
            cl["shared_gate_up"].append(
                torch.stack(
                    [g("mlp.gate_proj.weight").t(), g("mlp.up_proj.weight").t()], 1
                ).contiguous()
            )
            cl["shared_down"].append(g("mlp.down_proj.weight").t().contiguous())
        self.n_groups = tc.num_code_groups
        self.cp_heads = [
            ck.get(f"talker.code_predictor.lm_head.{i}.weight").to(bf).to(device)
            for i in range(self.n_groups - 1)
        ]
        self.cp_emb = [
            ck.get(f"talker.code_predictor.model.codec_embedding.{i}.weight").to(bf)
            for i in range(self.n_groups - 1)
        ]  # host copies [2048, H]
        self.cp = _DecoderStack(
            cl,
            ck.get("talker.code_predictor.model.norm.weight").to(bf),
            None,
            H=H,
            n_q=cpc.num_attention_heads,
            n_kv=cpc.num_key_value_heads,
            s_max=256,
            eps=cpc.rms_norm_eps,
            rope_theta=_rope_theta(cpc),
            top_k=1,
            ep_offset=torch.zeros(P, 1),
            replica=replica,
            attn_ar=0,
            mlp_ar=0,
            dev=device,
            batch=self.CP_BATCH,
        )

        # ---------------- thinker embed -> text projection ----------------
        tp_w = ck.prefix("talker.text_projection.")
        self.text_proj = _TextProjection(
            ck.get("thinker.model.embed_tokens.weight").to(bf),
            tp_w["linear_fc1.weight"].to(bf),
            tp_w["linear_fc1.bias"].to(bf),
            tp_w["linear_fc2.weight"].to(bf),
            tp_w["linear_fc2.bias"].to(bf),
            device,
        )

        hp_w = ck.prefix("talker.hidden_projection.")
        self.hidden_proj = _HiddenProjection(
            hp_w["linear_fc1.weight"].to(bf),
            hp_w["linear_fc1.bias"].to(bf),
            hp_w["linear_fc2.weight"].to(bf),
            hp_w["linear_fc2.bias"].to(bf),
            device,
        )
        self.aux_buf = None  # thinker prefill capture buffer, bound by the worker

        # ---------------- code2wav ----------------
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

        c2w = Qwen3OmniMoeCode2Wav(cfg.code2wav_config).to(bf).eval()
        c2w.load_state_dict(ck.prefix("code2wav."), strict=True)
        c2w.code_offset = c2w.code_offset.to(torch.int32)
        _swap_gelu(c2w)
        self.upsample = int(c2w.total_upsample)
        self.c2w = _Code2Wav(c2w.to(device))

        backend = envs.get_compile_backend_name()
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        comp = lambda m: torch.compile(m, backend=backend, fullgraph=True, dynamic=False)  # noqa: E731
        self.cp_c = comp(self.cp)
        self.text_proj_c, self.c2w_c = comp(self.text_proj), comp(self.c2w)
        self.hidden_proj_c = comp(self.hidden_proj)
        # Session slots: max_sessions decode rows + one scratch row for batch padding.
        self.state = _SessionState(max_sessions, self.vocab, H, device)
        self.code = _CodeGraph(
            self.cp,
            self.state,
            self.codec_emb,
            self.cp_emb,
            self.cp_heads,
            self.vocab,
            tc.codec_eos_token_id,
            1.05,
            device,
        )
        self.step = _TalkerStep(self.talker, self.state)
        self.state_io = _StateIO(self.state)
        self.code_c, self.step_c, self.state_io_c = (
            comp(self.code),
            comp(self.step),
            comp(self.state_io),
        )
        # Fused frame graphs per batch bucket. Each batch size needs its own flat CP cache;
        # the weights / tables are shared with the CP_BATCH instances (no extra HBM).
        self.frame_c = {}
        for b in self.BATCH_BUCKETS:
            if b == self.CP_BATCH:
                cp_b, code_b = self.cp, self.code
            else:
                shared = {
                    nm: [getattr(self.cp, f"{nm}_{li}") for li in range(self.cp.L)]
                    for nm in self.cp.names
                    if nm not in ("K_cache", "V_cache")
                }
                cp_b = _DecoderStack(
                    shared,
                    self.cp.norm_w,
                    None,
                    H=H,
                    n_q=cpc.num_attention_heads,
                    n_kv=cpc.num_key_value_heads,
                    s_max=256,
                    eps=cpc.rms_norm_eps,
                    rope_theta=_rope_theta(cpc),
                    top_k=1,
                    ep_offset=self.cp.ep_offset.cpu(),
                    replica=replica,
                    attn_ar=0,
                    mlp_ar=0,
                    dev=device,
                    batch=b,
                )
                cp_b.inv_freq = self.cp.inv_freq
                code_b = _CodeGraph.__new__(_CodeGraph)
                nn.Module.__init__(code_b)
                code_b.cp, code_b.state, code_b.n_cp, code_b.rep = (
                    cp_b,
                    self.state,
                    self.code.n_cp,
                    self.code.rep,
                )
                for nm in ("codec_emb", "cp_emb", "cp_heads", "suppress"):
                    code_b.register_buffer(nm, getattr(self.code, nm), persistent=False)
            self.frame_c[b] = comp(_FrameGraph(code_b, self.step))
        # Whole-prompt talker prefill (context encoding) for prompts <= CTE_BUCKETS[-1] rows.
        self.cte_c = comp(
            _TalkerPrefill(
                self.talker,
                self.state,
                n_experts=E,
                e0=e0,
                rope_theta=_rope_theta(txt),
                all_reduce=tp.all_reduce,
            )
        )
        self.chunk_c = comp(
            _TalkerChunkPrefill(
                self.talker,
                self.state,
                n_experts=E,
                e0=e0,
                rope_theta=_rope_theta(txt),
                all_reduce=tp.all_reduce,
                rank=self.rank,
                world=self.world,
            )
        )
        self.rope_sel = rope_axis_select(tc)  # [d/2] M-RoPE axis of each rotary frequency
        self.free_rows = list(range(max_sessions))
        self._tail = {}
        logger.info(
            "Qwen3-Omni speech runtime loaded on rank %d in %.1fs", self.rank, time.time() - t0
        )

    # ------------------------------------------------------------------ helpers

    def _dev(self, t):
        return t.to(self.device)

    FRAME_S = 0.08  # audio seconds per codec frame (12.5 Hz)
    SYNC_EVERY = 8  # host sync every N back-to-back graph launches
    PROJ_BUCKETS = (64, 256, 1024)  # row buckets of the projections; longer inputs loop in 1024s

    def _proj_buckets(self, n: int):
        """Split n rows into (start, count, bucket) calls over PROJ_BUCKETS."""
        out, start, big = [], 0, self.PROJ_BUCKETS[-1]
        while start < n:
            k = min(big, n - start)
            out.append((start, k, next(b for b in self.PROJ_BUCKETS if b >= k)))
            start += k
        return out

    def _text_projection(self, ids: list[int]) -> torch.Tensor:
        """[N] thinker token ids -> [N, H] talker text embeddings (host bf16)."""
        outs = []
        for start, k, nb in self._proj_buckets(len(ids)):
            x = torch.zeros(nb, dtype=torch.int32)
            x[:k] = torch.tensor(ids[start : start + k], dtype=torch.int32)
            with torch.no_grad():
                outs.append(self.text_proj_c(self._dev(x)).cpu()[:k])
        return (
            torch.cat(outs)
            if outs
            else torch.zeros(0, self.codec_emb.shape[1], dtype=torch.bfloat16)
        )

    def _mm_projection(self, positions: list[int]) -> torch.Tensor:
        """Thinker capture-buffer rows -> hidden_projection(rows) [n, H] (host bf16)."""
        if self.aux_buf is None:
            raise ValueError("thinker hidden-state capture buffer is not bound")
        outs = []
        for start, k, nb in self._proj_buckets(len(positions)):
            rows = torch.full(
                (nb,), self.aux_buf.shape[0] - 1, dtype=torch.int32
            )  # pad -> scratch row
            rows[:k] = torch.tensor(positions[start : start + k], dtype=torch.int32)
            with torch.no_grad():
                outs.append(self.hidden_proj_c(self.aux_buf, self._dev(rows)).cpu()[:k])
        return torch.cat(outs)

    def warmup(self, c2w_buckets: tuple[int, ...] | None = None) -> None:
        """Compile every graph a request can reach (scratch block / padding row only)."""
        t0 = time.time()
        H = self.codec_emb.shape[1]
        for nb in self.PROJ_BUCKETS:
            self._text_projection([0] * nb)
        pad = self.state.pad_row
        zero0 = torch.zeros(self.CP_BATCH, self.vocab)
        zero_c = torch.zeros(self.CP_BATCH, self.n_groups - 1, self.cp_emb[0].shape[0])
        self.read_state(pad)
        self.reset_row(pad)
        for S in self.CTE_BUCKETS:  # whole-prompt prefill (padding -> scratch block 0)
            self._talker_cte(
                torch.zeros(S, H, dtype=torch.bfloat16), [0] * (-(-S // self.BLOCK)), pad
            )
        for ctx in self.ctx_buckets:
            for C in self.CHUNK_ROWS:  # long-prompt prefill chunks (all writes -> scratch)
                if ctx >= C:
                    self._talker_chunk(torch.zeros(C, H, dtype=torch.bfloat16), 0, [0], ctx, pad, C)
            for B in self.BATCH_BUCKETS:  # fused decode frames
                self.frame_step(
                    [pad] * B,
                    zero0[:B],
                    zero_c[:B],
                    torch.ones(B, 4),
                    torch.zeros(B, H, dtype=torch.bfloat16),
                    [ctx - 1] * B,
                    [[]] * B,
                )
        if self.rank == 0:
            for b in c2w_buckets or self.C2W_WARM:
                self._decode_chunk(np.zeros((self.n_groups, b), np.int64), 0)
        logger.info(
            "Qwen3-Omni speech graphs warm on rank %d: %.1fs (ctx buckets %s, batch %s)",
            self.rank,
            time.time() - t0,
            self.ctx_buckets,
            self.BATCH_BUCKETS,
        )

    # ---- talker on the paged pool

    def _bucket(self, n_tokens: int) -> int:
        """Smallest context bucket (tokens) holding ``n_tokens``."""
        for c in self.ctx_buckets:
            if c >= n_tokens:
                return c
        raise ValueError(
            f"talker context {n_tokens} exceeds the largest bucket {self.ctx_buckets[-1]}"
        )

    def _table(self, blocks: list[int], nb: int) -> list[int]:
        return blocks[:nb] + [0] * (nb - min(nb, len(blocks)))  # pad with the scratch block

    def _slot(self, blocks: list[int], p: int) -> int:
        return blocks[p // self.BLOCK] * self.BLOCK + p % self.BLOCK

    CTE_BUCKETS = (64, 128, 256, 512)

    def _rope_rows(self, pos3: torch.Tensor | None, c0: int, n: int) -> torch.Tensor:
        """[n, d/2] f32 rotary positions of prompt rows [c0, c0 + n): per frequency, the M-RoPE
        axis it rotates with; sequential when ``pos3`` is None (or past its end: padding)."""
        d2 = self.rope_sel.shape[0]
        out = torch.arange(c0, c0 + n, dtype=torch.float32)[:, None].expand(n, d2).clone()
        if pos3 is not None:
            k = max(0, min(n, pos3.shape[1] - c0))
            out[:k] = pos3[:, c0 : c0 + k][self.rope_sel].t()
        return out

    def _talker_cte(self, rows_in: torch.Tensor, blocks: list[int], row: int, pos3=None) -> None:
        Np, H = rows_in.shape
        S = next(b for b in self.CTE_BUCKETS if b >= Np)
        x = torch.zeros(S, H, dtype=torch.bfloat16)
        x[:Np] = rows_in
        blk = torch.zeros(S, dtype=torch.int64)
        off = torch.zeros(S, dtype=torch.int64)
        if Np:
            i = torch.arange(Np)
            blk[:Np] = torch.tensor(blocks, dtype=torch.int64)[i // self.BLOCK]
            off[:Np] = i % self.BLOCK
        with torch.no_grad():
            self.cte_c(
                self._dev(x),
                self._dev(self._rope_rows(pos3, 0, S)),
                self._dev(torch.tensor([Np], dtype=torch.int64)),
                self._dev(blk),
                self._dev(off),
                self._dev(torch.tensor([row], dtype=torch.int32)),
            ).cpu()

    def _talker_chunk(
        self, rows: torch.Tensor, c0: int, blocks: list[int], ctx: int, row, C, pos3=None
    ):
        """Rows [n <= C, H] of a session's prompt at positions [c0, c0 + n) in a C-row chunk,
        over the context bucket ``ctx`` (>= c0 + C); ``pos3`` [3, Np] M-RoPE positions."""
        H = rows.shape[1]
        n = rows.shape[0]
        x = torch.zeros(C, H, dtype=torch.bfloat16)
        x[:n] = rows
        blk = torch.zeros(C, dtype=torch.int64)
        off = torch.zeros(C, dtype=torch.int64)
        if n and blocks != [0]:
            p = torch.arange(c0, c0 + n)
            blk[:n] = torch.tensor(blocks, dtype=torch.int64)[p // self.BLOCK]
            off[:n] = p % self.BLOCK
        table = torch.tensor([self._table(blocks, ctx // self.BLOCK)], dtype=torch.int32)
        with torch.no_grad():
            return self.chunk_c(
                self._dev(x),
                self._dev(self._rope_rows(pos3, c0, C)),
                self._dev(blk),
                self._dev(off),
                self._dev(table),
                self._dev(torch.tensor([c0], dtype=torch.int32)),
                self._dev(torch.tensor([max(n, 1) - 1], dtype=torch.int64)),
                self._dev(torch.tensor([row], dtype=torch.int32)),
            )

    def chunk_rows(self, Np: int) -> int:
        """Chunk size of the chunked talker prefill of an Np-row prompt."""
        return next((c for c in self.CHUNK_ROWS if Np <= c), self.CHUNK_ROWS[-1])

    def talker_prefill(self, rows_in: torch.Tensor, blocks: list[int], row: int, pos3=None) -> None:
        """Run a session's prefill rows [Np, H] (host bf16) into its blocks and state row:
        one dense graph up to CTE_BUCKETS[-1] rows, else CHUNK_ROWS-row chunks over the
        paged KV (segmented attention, sparse experts). ``pos3`` [3, Np]: M-RoPE positions
        (``talker_rope_positions``; None = sequential)."""
        Np = rows_in.shape[0]
        if Np <= self.CTE_BUCKETS[-1]:
            return self._talker_cte(rows_in, blocks, row, pos3)
        C = self.chunk_rows(Np)
        r, t0 = None, time.time()
        for k, c0 in enumerate(range(0, Np, C)):
            r = self._talker_chunk(
                rows_in[c0 : c0 + C], c0, blocks, self._bucket(c0 + C), row, C, pos3
            )
            if (k + 1) % self.SYNC_EVERY == 0:
                r.cpu()
        r.cpu()
        if self.rank == 0:
            logger.info(
                "talker prefill: %d rows in %d chunks, %.0f ms",
                Np,
                -(-Np // C),
                1e3 * (time.time() - t0),
            )

    def talker_step(
        self,
        acc_d,
        text: torch.Tensor,
        pos: list[int],
        blocks: list[list[int]],
        rows: list[int],
        deltas: list[float] | None = None,
    ):
        """One decode step for len(rows) sessions (already padded to a batch bucket).

        ``acc_d`` [CP_BATCH, H] fp32 on device (code-embedding sums; the first B rows are
        used), ``text`` [B, H] host bf16, ``deltas`` M-RoPE offsets (default 0).
        """
        B = len(rows)
        nb = self._bucket(max(p + 1 for p in pos)) // self.BLOCK
        tb = torch.tensor([self._table(bl, nb) for bl in blocks], dtype=torch.int32)
        sl = torch.tensor(
            [[self._slot(bl, p) if bl else 0] for bl, p in zip(blocks, pos)], dtype=torch.int32
        )
        with torch.no_grad():
            self.step_c(
                acc_d.view(acc_d.shape[0], 1, -1),
                self._dev(torch.tensor(pos, dtype=torch.int32).view(B, 1)),
                self._dev(tb),
                self._dev(sl),
                self._dev(torch.tensor(rows, dtype=torch.int32)),
                text=self._dev(text.contiguous()),
                delta=self._dev(torch.tensor(deltas or [0.0] * B, dtype=torch.float32).view(B, 1)),
            )

    def frame_step(
        self,
        rows: list[int],
        noise0: torch.Tensor,
        noise_c: torch.Tensor,
        sp: torch.Tensor,
        text: torch.Tensor,
        pos: list[int],
        blocks: list[list[int]],
        deltas: list[float] | None = None,
    ) -> torch.Tensor:
        """One fused frame (codes + talker step) for B = len(rows) sessions, B a batch bucket
        (padding rows: state.pad_row, zero noise, empty block list), ``deltas`` their M-RoPE
        offsets (default 0). -> codes [B, 16] host."""
        B = len(rows)
        nb = self._bucket(max(p + 1 for p in pos)) // self.BLOCK
        tb = torch.tensor([self._table(bl, nb) for bl in blocks], dtype=torch.int32)
        sl = torch.tensor(
            [[self._slot(bl, p) if bl else 0] for bl, p in zip(blocks, pos)], dtype=torch.int32
        )
        with torch.no_grad():
            codes = self.frame_c[B](
                self._dev(torch.tensor(rows, dtype=torch.int32)),
                self._dev(noise0),
                self._dev(noise_c),
                self._dev(sp),
                self._dev(text.contiguous()),
                self._dev(torch.tensor(pos, dtype=torch.int32).view(B, 1)),
                self._dev(tb),
                self._dev(sl),
                self._dev(torch.tensor(deltas or [0.0] * B, dtype=torch.float32).view(B, 1)),
            )
        return codes.cpu()

    def code_step(
        self, rows: list[int], noise0: torch.Tensor, noise_c: torch.Tensor, sp: torch.Tensor
    ):
        """CB0 + 15 residual codes for len(rows) sessions -> (codes [B, 16] host, embedding sum [B, H] device)."""
        with torch.no_grad():
            codes_d, acc_d = self.code_c(
                self._dev(torch.tensor(rows, dtype=torch.int32)),
                self._dev(noise0),
                self._dev(noise_c),
                self._dev(sp),
            )
        return codes_d.cpu(), acc_d

    def read_state(self, row: int):
        """(talker logits [V] fp32, hidden [1, H] bf16) of one session row, on the host."""
        with torch.no_grad():
            lg, h = self.state_io_c(self._dev(torch.tensor([row], dtype=torch.int32)))
        return lg.cpu()[0], h.cpu()

    def reset_row(self, row: int) -> None:
        """Clear a session row's repetition-penalty history."""
        with torch.no_grad():
            self.state_io_c(self._dev(torch.tensor([row], dtype=torch.int32)), reset=True)

    def _cp(
        self, x: torch.Tensor, pos0: int, g: int, forced: int | None = None, rec: list | None = None
    ) -> int:
        S, Bc = x.shape[0], self.CP_BATCH
        pos = torch.arange(pos0, pos0 + S, dtype=torch.int32).view(1, S).expand(Bc, S).contiguous()
        xb = x.view(1, S, -1).expand(Bc, S, -1).contiguous()  # row 0 is ours, the rest padding
        with torch.no_grad():
            logits, _ = self.cp_c(self._dev(xb), self._dev(pos), self.cp_heads[g])
        lg = logits.cpu().view(Bc, S, -1)[0, -1]
        if rec is not None:
            rec.append(lg)
        return int(torch.argmax(lg)) if forced is None else int(forced)

    def _sample_codec(self, logits: torch.Tensor, history: list[int], rep_penalty: float) -> int:
        lg = logits.float().clone()
        eos = self.cfg.talker_config.codec_eos_token_id
        keep = lg[eos].clone()
        lg[self.vocab - 1024 :] = -float("inf")
        lg[eos] = keep
        if rep_penalty != 1.0 and history:
            idx = torch.tensor(sorted(set(history)))
            v = lg[idx]
            lg[idx] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)
        return int(torch.argmax(lg))

    def _decode_chunk(self, codes: np.ndarray, ctx: int) -> np.ndarray:
        """codes [16, n] whose first ``ctx`` frames are left context -> wav of the rest."""
        n = codes.shape[1]
        out = []
        # long chunks (only at a final flush) go through the regular chunked path
        if n > self.C2W_BUCKETS[-1]:
            w = self._code2wav(codes)
            return w[ctx * self.upsample :]
        nb = next(b for b in self.C2W_BUCKETS if b >= n)
        x = torch.zeros(1, codes.shape[0], nb, dtype=torch.int32)
        x[0, :, :n] = torch.from_numpy(codes.astype(np.int32))
        with torch.no_grad():
            w = self.c2w_c(self._dev(x)).cpu().float().reshape(-1)
        tail = self._tail.setdefault(nb, nb * self.upsample - w.numel())
        w = w[: n * self.upsample - tail]
        out.append(w[ctx * self.upsample :])
        return torch.cat(out).numpy()

    def _code2wav(self, codes: np.ndarray) -> np.ndarray:
        """codes [16, F] -> wav, HF ``chunked_decode`` semantics (300-frame chunks, 25 frames left context)."""
        F = codes.shape[1]
        out, start = [], 0
        while start < F:
            end = min(start + self.C2W_CHUNK, F)
            ctx = self.C2W_LEFT if start - self.C2W_LEFT > 0 else start
            chunk = codes[:, start - ctx : end]
            n = chunk.shape[1]
            nb = next(b for b in self.C2W_BUCKETS if b >= n)
            x = torch.zeros(1, codes.shape[0], nb, dtype=torch.int32)
            x[0, :, :n] = torch.from_numpy(chunk.astype(np.int32))
            with torch.no_grad():
                w = self.c2w_c(self._dev(x)).cpu().float().reshape(-1)
            # Everything is causal, so right padding only adds trailing samples. The
            # transposed convolutions trim a fixed tail per decode: keep n*up - tail.
            tail = self._tail.setdefault(nb, nb * self.upsample - w.numel())
            w = w[: n * self.upsample - tail]
            out.append(w[ctx * self.upsample :])
            start = end
        return torch.cat(out).numpy()

    # ------------------------------------------------------------------ main loop

    def generate(
        self,
        prompt_ids: list[int],
        output_ids: list[int],
        speaker: str = "ethan",
        max_frames: int = 1500,
        rep_penalty: float = 1.05,
        decode_wav: bool = True,
        force_codes: np.ndarray | None = None,
        return_inputs: bool = False,
        fused: bool = True,
        sampling: SpeechSampling | None = None,
        mm_grids: dict | None = None,
        capture_offset: int = 0,
    ) -> SpeechResult:
        """``force_codes`` [16, F]: teacher-force these codes and record every step's logits
        (``timings['talker_logits']`` [F, V], ``timings['cp_logits']`` [F, 15, 2048]).
        ``mm_grids``: image / video grids (``mm_grids_from_features`` layout) of the prompt.
        Multimodal rows come from capture-buffer rows ``position + capture_offset`` (the
        request's first KV slot when its blocks are contiguous)."""
        cfg, tc = self.cfg, self.cfg.talker_config
        tm = {}
        t0 = time.time()
        prefill, trailing, tts_pad = assemble_talker_inputs(
            cfg,
            self.codec_emb,
            prompt_ids,
            output_ids,
            self._text_projection,
            speaker,
            mm_projection=lambda pos: self._mm_projection([p + capture_offset for p in pos]),
        )
        pos3, delta = talker_rope_positions(cfg, talker_input_ids(cfg, prompt_ids), mm_grids)
        tm["prep"] = time.time() - t0
        if return_inputs:
            tm["prefill"] = prefill.float().numpy().tobytes()
            tm["prefill_shape"] = list(prefill.shape)

        eos = tc.codec_eos_token_id
        if force_codes is not None:
            max_frames = force_codes.shape[1]
        Np = prefill.shape[0]
        assert Np + max_frames <= self.talker_s_max
        frames, rec_t, rec_c = [], [], []
        t1 = time.time()
        if fused and force_codes is None:
            # Same path as serving: one session through the batched graphs.
            st = SpeechStreamer(self, thinker_eos=-1)
            sess = st.add_rows(
                "__generate__",
                prefill,
                trailing,
                tts_pad,
                max_frames=max_frames,
                sampling=sampling or SpeechSampling(do_sample=False),
                pos3=pos3,
                rope_delta=delta,
            )
            st.activate_pending()
            if not sess.active:
                raise MemoryError("talker KV pool or session rows exhausted")
            tm["talker_prefill"] = time.time() - t1
            t2 = time.time()
            while not sess.done:
                st.run(64)
            frames = list(sess.frames)
            st.drop("__generate__")
        else:
            # Step by step on the host (reference / teacher forcing), on the same paged talker.
            row, blocks = self.free_rows[0], self.pool.alloc(Np + max_frames)
            try:
                self.reset_row(row)
                self.talker_prefill(prefill, blocks, row, pos3)
                tm["talker_prefill"] = time.time() - t1
                t2 = time.time()
                history = []
                for step in range(max_frames):
                    logits, h = self.read_state(row)
                    fc = None if force_codes is None else [int(v) for v in force_codes[:, step]]
                    if fc is not None:
                        rec_t.append(logits)
                    c0 = self._sample_codec(logits, history, rep_penalty) if fc is None else fc[0]
                    history.append(c0)
                    if c0 == eos:
                        break
                    # code predictor: [h, E0(c0)] at positions 0,1, then one group per step
                    e_c0 = self.codec_emb[c0]
                    rc = [] if fc is not None else None
                    code = self._cp(
                        torch.stack([h[0], e_c0]), 0, 0, None if fc is None else fc[1], rc
                    )
                    codes = [c0, code]
                    emb_sum = e_c0.float() + self.cp_emb[0][code].float()
                    for g in range(1, self.n_groups - 1):
                        code = self._cp(
                            self.cp_emb[g - 1][codes[-1]][None],
                            g + 1,
                            g,
                            None if fc is None else fc[g + 1],
                            rc,
                        )
                        codes.append(code)
                        emb_sum += self.cp_emb[g][code].float()
                    frames.append(codes)
                    if rc is not None:
                        rec_c.append(torch.stack(rc))
                    text = (trailing[step] if step < len(trailing) else tts_pad).view(1, -1)
                    acc = emb_sum.view(1, -1).expand(self.CP_BATCH, -1).contiguous()
                    self.talker_step(self._dev(acc), text, [Np + step], [blocks], [row], [delta])
            finally:
                self.pool.free(blocks)
        tm["talker_decode"] = time.time() - t2
        tm["frames"] = len(frames)
        if force_codes is not None:
            tm["talker_logits"] = torch.stack(rec_t).float().numpy().tobytes()
            tm["cp_logits"] = torch.stack(rec_c).float().numpy().tobytes()
        codes = (
            np.array(frames, dtype=np.int64).T if frames else np.zeros((self.n_groups, 0), np.int64)
        )

        wav = None
        if decode_wav and codes.shape[1]:
            t3 = time.time()
            wav = self._code2wav(codes)
            tm["code2wav"] = time.time() - t3
        tm["total"] = time.time() - t0
        return SpeechResult(codes=codes, wav=wav, timings=tm)


# ---------------------------------------------------------------------------
# Streaming sessions (driven per engine step by the serving worker)
# ---------------------------------------------------------------------------


@dataclass
class SpeechSession:
    """Speech state of one request, advanced incrementally alongside the thinker.

    ``prefill`` (host rows) is built on the step the thinker's prefill finishes,
    because the multimodal rows come from the thinker capture buffer, which the
    next prefill overwrites. The talker runs once the session gets a state row
    and KV blocks (``SpeechStreamer.activate_pending``).
    """

    req_id: str
    output_ids: list = field(default_factory=list)  # thinker tokens seen so far
    thinker_done: bool = False
    prefill: torch.Tensor | None = None
    tts_eos: torch.Tensor | None = None
    tts_pad: torch.Tensor | None = None
    rows: dict = field(default_factory=dict)  # frame index -> projected text row (host)
    trailing: list | None = None  # fixed text rows (offline generate), else from output_ids
    row: int = -1  # device state row (-1 = not active)
    blocks: list = field(default_factory=list)  # talker KV blocks
    Np: int = 0
    pos3: torch.Tensor | None = None  # [3, Np] prompt M-RoPE positions (None: sequential)
    rope_delta: float = 0.0  # decode rotary position = cache position + rope_delta
    step: int = 0
    frames: list = field(default_factory=list)
    done: bool = False  # codec EOS (or frame budget) reached
    audio_frames: int = 0  # frames already turned into audio
    max_frames: int = 4096
    noise: object = None  # _GumbelSource
    sp: torch.Tensor | None = None  # sampling params [4]
    t_add: float = 0.0
    t_first_frame: float | None = None
    inc: "_IncrementalPrefill | None" = None  # prefill built while the thinker's prefill runs

    @property
    def active(self) -> bool:
        return self.row >= 0


@dataclass
class _IncrementalPrefill:
    """A session's talker prefill fed in pieces (``SpeechStreamer.begin`` / ``part`` /
    ``final``). Rows run in the same chunks as ``talker_prefill`` would use for the whole
    prompt, as soon as a chunk is full and the session is active."""

    prompt_ids: list
    user: list  # prompt positions of the user rows (talker_user_positions)
    speaker: str
    n_user: int = 0  # user rows built so far
    rows: list = field(default_factory=list)  # built rows not run yet (host bf16)
    done: int = 0  # talker rows already run
    complete: bool = False  # all rows built (final() seen)
    t0: float = 0.0  # first chunk run


class SpeechStreamer:
    """Per-worker driver of the speech sessions, batched across requests.

    Up to ``rt.max_sessions`` sessions are active at once (a state row and KV
    blocks each); every ``run`` frame advances all active sessions that have
    their next text row, in one code-predictor call and one talker call padded
    to a batch bucket. All ranks see the same calls in the same order.
    """

    # first audio chunk in codec frames (80 ms each); vllm-omni's GPU deploy config uses 4
    FIRST_CHUNK = 2
    # later chunks: CHUNK new frames + LEFT frames of left context per code2wav call; 23 + 25
    # fills the 48-frame bucket (vLLM-Omni's GPU config streams 25 + 25)
    CHUNK = 23
    LEFT = 25

    def __init__(self, rt: "Qwen3OmniSpeechRuntime", thinker_eos: int):
        self.rt = rt
        self.eos_tok = thinker_eos
        self.sessions: dict[str, SpeechSession] = {}
        self.queue: list[str] = []
        V, cb = rt.vocab, rt.cp_emb[0].shape[0]
        self._zero0, self._zero_c = torch.zeros(V), torch.zeros(rt.n_groups - 1, cb)
        self._ones = torch.ones(4)

    # -- lifecycle
    def add(
        self,
        req_id: str,
        prompt_ids: list[int],
        first_token: int,
        speaker: str = "ethan",
        max_frames: int = 4096,
        sampling: SpeechSampling | None = None,
        capture_rows=None,
        mm_grids: dict | None = None,
    ) -> SpeechSession:
        """``capture_rows(positions) -> rows`` maps prompt positions to rows of the thinker
        capture buffer (the request's KV slots in serving); identity by default.
        ``mm_grids`` (``mm_grids_from_features``): image / video grids for the talker's 3D
        M-RoPE positions."""
        rt = self.rt
        mm = (
            rt._mm_projection
            if capture_rows is None
            else (lambda pos: rt._mm_projection(capture_rows(pos)))
        )
        # The prefill only depends on the first generated token; a dummy last token is never fed.
        prefill, _, tts_pad = assemble_talker_inputs(
            rt.cfg,
            rt.codec_emb,
            prompt_ids,
            [first_token, 0],
            rt._text_projection,
            speaker,
            mm_projection=mm,
        )
        pos3, delta = talker_rope_positions(rt.cfg, talker_input_ids(rt.cfg, prompt_ids), mm_grids)
        if pos3 is not None and rt.rank == 0:
            logger.info(
                "speech for %s: talker 3D M-RoPE over %d prompt rows, rope delta %.3f",
                req_id,
                pos3.shape[1],
                delta,
            )
        s = self.add_rows(
            req_id,
            prefill,
            None,
            tts_pad,
            max_frames=max_frames,
            sampling=sampling,
            pos3=pos3,
            rope_delta=delta,
        )
        s.output_ids = [first_token]
        if first_token == self.eos_tok:  # empty answer: nothing to say
            s.done = True
        return s

    def add_rows(
        self,
        req_id,
        prefill,
        trailing,
        tts_pad,
        max_frames=4096,
        sampling=None,
        pos3=None,
        rope_delta=0.0,
        Np: int | None = None,
    ) -> SpeechSession:
        """``prefill`` None: the rows come later (``begin``); ``Np`` gives their count."""
        rt = self.rt
        Np = prefill.shape[0] if prefill is not None else int(Np)
        assert pos3 is None or pos3.shape[1] == Np, (pos3.shape, Np)
        eos_row = rt._text_projection([rt.cfg.tts_eos_token_id])[0]
        max_frames = min(max_frames, rt.talker_s_max - Np)
        if max_frames < self.FIRST_CHUNK:
            logger.warning(
                "speech for %s: talker prompt of %d rows leaves no room in talker_s_max=%d; "
                "no audio for this request",
                req_id,
                Np,
                rt.talker_s_max,
            )
        sampling = sampling or SpeechSampling()
        s = SpeechSession(
            req_id,
            prefill=prefill,
            tts_eos=eos_row,
            tts_pad=tts_pad,
            trailing=trailing,
            max_frames=max_frames,
            Np=Np,
            pos3=pos3,
            rope_delta=float(rope_delta),
            noise=_GumbelSource(sampling, rt.vocab, rt.n_groups - 1, rt.cp_emb[0].shape[0]),
            sp=sampling.params(),
            t_add=time.time(),
        )
        self.sessions[req_id] = s
        if max_frames < self.FIRST_CHUNK:
            s.done, s.prefill = True, None
        else:
            self.queue.append(req_id)
        return s

    def drop(self, req_id: str) -> None:
        s = self.sessions.pop(req_id, None)
        if req_id in self.queue:
            self.queue.remove(req_id)
        if s is not None and s.active:
            self.rt.pool.free(s.blocks)
            self.rt.free_rows.append(s.row)
            s.row, s.blocks = -1, []

    def activate_pending(self) -> None:
        """Give queued sessions a state row + KV blocks and run their talker prefill (FIFO)."""
        rt = self.rt
        while self.queue and rt.free_rows:
            rid = self.queue[0]
            s = self.sessions.get(rid)
            if s is None or s.done:
                self.queue.pop(0)
                continue
            need = s.Np + s.max_frames
            if need > (rt.pool.n_blocks - 1) * rt.pool.block:
                logger.warning("speech for %s needs %d talker tokens > pool; skipped", rid, need)
                self.queue.pop(0)
                s.done = True
                continue
            if rt.pool.available() < need:
                break  # wait for a session to finish and free its blocks
            self.queue.pop(0)
            s.blocks = rt.pool.alloc(need)
            s.row = rt.free_rows.pop(0)
            rt.reset_row(s.row)
            if s.inc is not None:
                self._advance(s)
                continue
            rt.talker_prefill(s.prefill, s.blocks, s.row, s.pos3)
            s.prefill, s.pos3 = None, None  # host rows no longer needed

    # -- incremental prefill (split deployment): the user rows follow the thinker's prefill
    #    chunks (``part``), the assistant rows its first token (``final``)
    def begin(
        self,
        req_id: str,
        prompt_ids: list[int],
        speaker: str = "ethan",
        max_frames: int = 4096,
        sampling: SpeechSampling | None = None,
        mm_grids: dict | None = None,
    ) -> SpeechSession:
        rt = self.rt
        ids = talker_input_ids(rt.cfg, prompt_ids)
        pos3, delta = talker_rope_positions(rt.cfg, ids, mm_grids)
        tts_pad = rt._text_projection([rt.cfg.tts_pad_token_id])[0]
        s = self.add_rows(
            req_id,
            None,
            None,
            tts_pad,
            max_frames=max_frames,
            sampling=sampling,
            pos3=pos3,
            rope_delta=delta,
            Np=len(ids),
        )
        s.inc = _IncrementalPrefill(
            list(prompt_ids), talker_user_positions(rt.cfg, prompt_ids), speaker
        )
        return s

    def part(self, req_id: str, upto: int, mm_projection=None) -> None:
        """The thinker has run prompt positions [0, upto): build the user rows up to there.
        ``mm_projection(positions)`` maps this part's multimodal positions."""
        s = self.sessions.get(req_id)
        inc = s.inc if s is not None else None
        if inc is None or inc.complete:
            return
        k = bisect.bisect_left(inc.user, upto, lo=inc.n_user)
        if k > inc.n_user:
            pos = inc.user[inc.n_user : k]
            inc.rows.append(
                talker_user_rows(
                    self.rt.cfg, inc.prompt_ids, pos, self.rt._text_projection, mm_projection
                )
            )
            inc.n_user = k
        self._advance(s)

    def final(self, req_id: str, first_token: int, mm_projection=None) -> None:
        """The thinker's prefill is done and sampled ``first_token``: the remaining rows."""
        s = self.sessions.get(req_id)
        inc = s.inc if s is not None else None
        if inc is None or inc.complete:
            return
        self.part(req_id, len(inc.prompt_ids), mm_projection)
        rows, _ = talker_assistant_rows(
            self.rt.cfg,
            self.rt.codec_emb,
            inc.prompt_ids,
            first_token,
            self.rt._text_projection,
            inc.speaker,
        )
        inc.rows.append(rows)
        inc.complete = True
        s.output_ids = [first_token]
        if first_token == self.eos_tok:
            s.done = True
        self._advance(s)

    def _advance(self, s: SpeechSession) -> None:
        """Run the full chunks of built rows (all of them once complete) if s is active."""
        inc, rt = s.inc, self.rt
        if not s.active or s.done:
            if s.done and inc is not None:
                s.inc = None
            return
        if s.Np <= rt.CTE_BUCKETS[-1]:  # short prompt: one dense graph once complete
            if inc.complete:
                rt.talker_prefill(torch.cat(inc.rows), s.blocks, s.row, s.pos3)
                s.inc, s.pos3 = None, None
            return
        C = rt.chunk_rows(s.Np)
        buf = torch.cat(inc.rows) if len(inc.rows) > 1 else (inc.rows[0] if inc.rows else None)
        inc.rows = []
        ran = None
        while buf is not None and (buf.shape[0] >= C or (inc.complete and buf.shape[0])):
            if inc.t0 == 0.0:
                inc.t0 = time.time()
            ran = rt._talker_chunk(
                buf[:C], inc.done, s.blocks, rt._bucket(inc.done + C), s.row, C, s.pos3
            )
            inc.done += min(C, buf.shape[0])
            buf = buf[C:]
        if ran is not None:
            ran.cpu()
        if buf is not None and buf.shape[0]:
            inc.rows = [buf]
        if inc.complete and inc.done >= s.Np:
            if rt.rank == 0:
                logger.info(
                    "talker prefill: %d rows in %d chunks, %.0f ms from the first chunk "
                    "(overlapped with the thinker's prefill)",
                    s.Np,
                    -(-s.Np // C),
                    1e3 * (time.time() - inc.t0),
                )
            s.inc, s.pos3 = None, None

    # -- text rows: frame k is fed the thinker token output_ids[k+1], then tts_eos, then tts_pad
    def _row(self, s: SpeechSession, k: int):
        if s.trailing is not None:
            return s.trailing[k] if k < len(s.trailing) else s.tts_pad
        n = len(s.output_ids)
        i = k + 1
        if i < n and s.output_ids[i] != self.eos_tok:
            if k not in s.rows:
                # project every pending token in one call
                pend = [
                    j
                    for j in range(k, n - 1)
                    if j not in s.rows and s.output_ids[j + 1] != self.eos_tok
                ]
                for j, r in zip(
                    pend, self.rt._text_projection([s.output_ids[j + 1] for j in pend])
                ):
                    s.rows[j] = r
            return s.rows[k]
        eos_at = next((j for j in range(1, n) if s.output_ids[j] == self.eos_tok), None)
        if eos_at is None and s.thinker_done:
            eos_at = n
        if eos_at is None:
            return None  # wait for the thinker
        return s.tts_eos if i == eos_at else s.tts_pad

    def run(self, max_frames: int) -> int:
        """Advance the active sessions by up to ``max_frames`` frames; returns frames run."""
        rt = self.rt
        self.activate_pending()
        eos = rt.cfg.talker_config.codec_eos_token_id
        done_frames = 0
        for _ in range(max_frames):
            ready, texts = [], []
            for s in self.sessions.values():
                if s.active and not s.done and s.inc is None:
                    t = self._row(s, s.step)
                    if t is not None:
                        ready.append(s)
                        texts.append(t)
            if not ready:
                break
            n = len(ready)
            B = next(b for b in rt.BATCH_BUCKETS if b >= n)
            pad = B - n
            rows = [s.row for s in ready] + [rt.state.pad_row] * pad
            noise = [s.noise.next() for s in ready] + [(self._zero0, self._zero_c)] * pad
            sp = torch.stack([s.sp for s in ready] + [self._ones] * pad)
            text = torch.stack(texts + [texts[0]] * pad)
            pos = [s.Np + s.step for s in ready] + [0] * pad
            deltas = [s.rope_delta for s in ready] + [0.0] * pad
            codes = rt.frame_step(
                rows,
                torch.stack([x[0] for x in noise]),
                torch.stack([x[1] for x in noise]),
                sp,
                text,
                pos,
                [s.blocks for s in ready] + [[]] * pad,
                deltas,
            )
            now = time.time()
            for i, s in enumerate(ready):
                c = codes[i].tolist()
                s.step += 1
                if c[0] == eos:
                    s.done = True
                    continue
                s.frames.append(c)
                if s.t_first_frame is None:
                    s.t_first_frame = now
                if len(s.frames) >= s.max_frames:
                    s.done = True
            done_frames += 1
        # sessions that finished free their row / blocks for queued ones
        for s in self.sessions.values():
            if s.done and s.active:
                rt.pool.free(s.blocks)
                rt.free_rows.append(s.row)
                s.row, s.blocks = -1, []
        return done_frames

    def pop_audio(self, req_id: str, force: bool = False):
        """New waveform for ``req_id`` (np.float32) once a chunk is ready, else None.

        Each code2wav call decodes at most ``CHUNK`` new frames (``FIRST_CHUNK`` for the first
        one) plus ``LEFT`` frames of context, so it always fits the fast buckets; a backlog
        (the talker ran ahead) is decoded as several such calls."""
        s = self.sessions.get(req_id)
        if s is None:
            return None
        flush = force or s.done
        out = []
        while True:
            start, F = s.audio_frames, len(s.frames)
            need = self.FIRST_CHUNK if start == 0 else self.CHUNK
            if F - start < (1 if flush else need):
                break
            end = min(F, start + need)
            ctx = min(self.LEFT, start)
            codes = np.array(s.frames[start - ctx : end], dtype=np.int64).T
            s.audio_frames = end
            out.append(self.rt._decode_chunk(codes, ctx))
        return np.concatenate(out) if out else None

    def finished(self, req_id: str) -> bool:
        s = self.sessions.get(req_id)
        return s is None or (s.done and s.audio_frames >= len(s.frames))


# ---------------------------------------------------------------------------
# Worker entry points (called by name through LLM.collective_rpc)
# ---------------------------------------------------------------------------


def _speech_init(
    self, model_path: str | None = None, talker_s_max: int = 69632, kv_fp8: bool = True
):
    if getattr(self, "_qwen3_omni_speech", None) is None:
        path = model_path or self.model_config.model
        self._qwen3_omni_speech = Qwen3OmniSpeechRuntime(
            path, self.device, talker_s_max=talker_s_max, kv_fp8=kv_fp8
        )
    return True


def _thinker_capture_buffer(worker):
    model = getattr(worker.model_runner, "model", None)
    model = getattr(model, "_orig_mod", model)
    for m in model.modules() if model is not None else ():
        if hasattr(m, "aux_hidden_buf"):
            return m.aux_hidden_buf
    return None


def _speech_generate(
    self,
    prompt_ids,
    output_ids,
    speaker="ethan",
    max_frames=1500,
    decode_wav=True,
    force_codes=None,
    return_inputs=False,
    fused=True,
    sampling=None,
    mm_grids=None,
    capture_offset=0,
):
    rt = self._qwen3_omni_speech
    if rt.aux_buf is None:
        rt.aux_buf = _thinker_capture_buffer(self)
    fc = None if force_codes is None else np.asarray(force_codes, dtype=np.int64)
    r = rt.generate(
        prompt_ids,
        output_ids,
        speaker=speaker,
        max_frames=max_frames,
        decode_wav=decode_wav and rt.rank == 0,
        force_codes=fc,
        return_inputs=return_inputs,
        fused=fused,
        sampling=None if sampling is None else SpeechSampling(**sampling),
        mm_grids=mm_grids,
        capture_offset=capture_offset,
    )
    # Plain lists / bytes: the RPC serializer does not round-trip numpy arrays.
    return {
        "rank": rt.rank,
        "codes": r.codes.tolist(),
        "wav": None if r.wav is None else r.wav.astype(np.float32).tobytes(),
        "timings": r.timings,
    }


def _speech_multi(self, jobs, stagger=0, max_frames=400, decode_wav=False):
    """Run several speech sessions concurrently in one streamer (batching test).

    ``jobs``: list of dicts {prompt_ids, output_ids, sampling (dict | None)}; session i
    joins after ``i * stagger`` frames. Returns per-session codes and frame timing."""
    rt = self._qwen3_omni_speech
    cfg = rt.cfg
    st = SpeechStreamer(rt, thinker_eos=-1)
    t0 = time.time()
    preps = []
    for j in jobs:
        prefill, trailing, tts_pad = assemble_talker_inputs(
            cfg,
            rt.codec_emb,
            j["prompt_ids"],
            j["output_ids"],
            rt._text_projection,
            "ethan",
            mm_projection=rt._mm_projection,
        )
        smp = j.get("sampling")
        preps.append(
            (
                prefill,
                trailing,
                tts_pad,
                SpeechSampling(**smp) if smp else SpeechSampling(do_sample=False),
            )
        )
    added, n_run, batch_hist = 0, 0, []
    while True:
        while added < len(preps) and n_run >= added * stagger:
            pf, tr, tp, smp = preps[added]
            st.add_rows(f"s{added}", pf, tr, tp, max_frames=max_frames, sampling=smp)
            added += 1
        st.activate_pending()
        live = [s for s in st.sessions.values() if s.active and not s.done]
        if not live and added == len(preps):
            break
        batch_hist.append(len(live))
        st.run(1)
        n_run += 1
    dt = time.time() - t0
    out = {
        "rank": rt.rank,
        "time": dt,
        "steps": n_run,
        "batch_hist": batch_hist,
        "codes": [np.asarray(st.sessions[f"s{i}"].frames).T.tolist() for i in range(len(preps))],
    }
    if decode_wav and rt.rank == 0:
        out["wavs"] = [
            rt._code2wav(np.asarray(st.sessions[f"s{i}"].frames, dtype=np.int64).T)
            .astype(np.float32)
            .tobytes()
            for i in range(len(preps))
        ]
    for i in range(len(preps)):
        st.drop(f"s{i}")
    return out


def install_worker_methods() -> None:
    """Attach the speech RPC methods to vllm_neuron's NeuronWorker (idempotent)."""
    try:
        from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker
    except Exception:  # noqa: BLE001 - not on a Neuron worker
        return
    NeuronWorker.qwen3_omni_speech_init = _speech_init
    NeuronWorker.qwen3_omni_speech_generate = _speech_generate
    NeuronWorker.qwen3_omni_speech_multi = _speech_multi
