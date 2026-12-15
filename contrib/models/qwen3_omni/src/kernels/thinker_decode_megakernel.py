# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni thinker decode megakernel: every decoder layer in one NKI kernel.

One NEFF runs the whole 48-layer stack for a decode step on each TP/EP rank::

    for li in layers:
        a   = attention_block_tkg(x)      # RMSNorm, QKV, QK-norm, RoPE, paged attn, KV write, O-proj
        h   = x + all_reduce_tp(a)
        m   = ep_moe_v3(h)                # RMSNorm, router top-k, this rank's experts (+ shared expert)
        x   = h + all_reduce_ep(m)

The layer-invariant attention control (RoPE cos/sin, block table, active
mask, positions, KV write slots, EP offset) is computed once by the caller and
shared by all layers. TP and EP span the same 4 ranks, so both all-reduces use
one replica group and run as in-kernel collectives; nothing returns to the host
between layers.

NKI rejects Python lists as kernel arguments, so the generated entry point
takes every per-layer tensor (weights and KV caches) as an explicit
``{name}_{layer}`` parameter; see ``layer_kwargs``. The KV caches are written
in place.

Two data flows:

* ``sbuf_flow=1`` (thinker): the residual stream stays in SBUF for all layers,
  attention and MoE exchange SBUF tensors directly, both reductions are
  SBUF-to-SBUF (``ar_mode=2``: all-gather + local fp32 sum), and the next
  layer's attention weights are prefetched during the current layer.
* ``sbuf_flow=0`` (talker, code predictor): layers hand off through HBM with
  ``nccl.all_reduce``; supports dense / shared-expert MLPs and replicated
  attention (``attn_ar`` / ``mlp_ar``).
"""

from __future__ import annotations

import linecache
import os
import threading

import nki
import nki.collectives as nccl
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.common_types import QuantizationType
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info
from nkilib.core.utils.logging import get_logger
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg
from qwen3_omni_neuron.kernels.ep_moe_v2 import ep_moe_v2_body
from qwen3_omni_neuron.kernels.ep_moe_v3 import (
    ep_moe_v3_body,
    ep_moe_v3_buffers,
    ep_moe_v3_preload,
)

MAX_LAYERS = 48


# ---------------------------------------------------------------------------
# Op-name scoping. The NKI tracer requires every *named* op in a kernel to have
# a unique name, and nkilib sub-kernels use fixed names (e.g. attention_tkg's
# "rope_pos_ids_load"), so inlining them once per layer collides. While a scope
# is active, named ops get the scope prefix; outside a scope nothing changes.
# ---------------------------------------------------------------------------

_OP_NAME_PREFIX = [""]


def _install_op_name_scope() -> None:
    from nki._backends.mlir_tracer.context import MLIRTracerContext

    if getattr(MLIRTracerContext.setup_loc, "_qwen3_omni_scoped", False):
        return
    orig = MLIRTracerContext.setup_loc

    def setup_loc(self, name=None):
        if name and _OP_NAME_PREFIX[0]:
            name = _OP_NAME_PREFIX[0] + name
        return orig(self, name)

    setup_loc._qwen3_omni_scoped = True
    MLIRTracerContext.setup_loc = setup_loc


_install_op_name_scope()


class _op_name_scope:
    """Prefix the names of ops traced inside the ``with`` block."""

    def __init__(self, prefix: str):
        self.prefix = prefix

    def __enter__(self):
        self.saved = _OP_NAME_PREFIX[0]
        _OP_NAME_PREFIX[0] = self.saved + self.prefix
        return self

    def __exit__(self, *exc):
        _OP_NAME_PREFIX[0] = self.saved
        return False


def _residual_add(dst_hbm, a_hbm, b_hbm, BxS: int, H: int, dtype, prg_id: int, n_prgs: int):
    """dst = a + b for [BxS, H] HBM tensors; each core handles half of H."""
    Hs = H // n_prgs
    a_sb = nl.ndarray((BxS, Hs), dtype=dtype, buffer=nl.sbuf)
    b_sb = nl.ndarray((BxS, Hs), dtype=dtype, buffer=nl.sbuf)
    o_sb = nl.ndarray((BxS, Hs), dtype=dtype, buffer=nl.sbuf)
    cols = nl.ds(prg_id * Hs, Hs)
    nisa.dma_copy(dst=a_sb, src=a_hbm.reshape((BxS, H))[:, cols])
    nisa.dma_copy(dst=b_sb, src=b_hbm.reshape((BxS, H))[:, cols])
    nisa.tensor_tensor(dst=o_sb, data1=a_sb, data2=b_sb, op=nl.add)
    nisa.dma_copy(dst=dst_hbm.reshape((BxS, H))[:, cols], src=o_sb)


def _hbm_copy_half(dst_hbm, src_hbm, BxS: int, H: int, dtype, prg_id: int, n_prgs: int):
    """dst = src for [BxS, H] HBM tensors; each core copies its half of H."""
    Hs = H // n_prgs
    t = nl.ndarray((BxS, Hs), dtype=dtype, buffer=nl.sbuf)
    cols = nl.ds(prg_id * Hs, Hs)
    nisa.dma_copy(dst=t, src=src_hbm.reshape((BxS, H))[:, cols])
    nisa.dma_copy(dst=dst_hbm.reshape((BxS, H))[:, cols], src=t)


# ---------------------------------------------------------------------------
# SBUF data flow (sbuf_flow=1). Each physical core c keeps its half of the residual
# stream in SBUF as x[p, j, t] <-> h = c * H / 2 + J * p + j (J = H / 256): the layout
# attention_block_tkg produces with transposed_out + out_in_sb, and that ep_moe_v3
# produces with out_att. The full [128, T, H / 128] input attention and the MoE consume
# is assembled by swapping halves with the other core (sendrecv); the all-reduces run
# SBUF to SBUF. No HBM round trip and no core barrier between modules.
# ---------------------------------------------------------------------------


def _full_from_half(x, T: int, J: int, c: int, n_prgs: int, dtype):
    """[P, J, T] own half -> [P, T, n_prgs * J] full input (k = c' * J + j)."""
    X = nl.ndarray((128, T, n_prgs * J), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=X[:, :, c * J : (c + 1) * J], src=x.ap(pattern=[[J * T, 128], [1, T], [T, J]], offset=0)
    )
    if n_prgs > 1:
        o = 1 - c
        xo = nl.ndarray((128, J, T), dtype=dtype, buffer=nl.sbuf)
        nisa.sendrecv(src=x, dst=xo, send_to_rank=o, recv_from_rank=o, pipe_id=0)
        nisa.tensor_copy(
            dst=X[:, :, o * J : (o + 1) * J],
            src=xo.ap(pattern=[[J * T, 128], [1, T], [T, J]], offset=0),
        )
    return X


def _ar_add_sb(res, part, T: int, J: int, dtype, rg, mode: int, R: int, skip: bool = False):
    """res + all_reduce(part) for [P, J, T] SBUF tiles (this core's half)."""
    F = J * T
    if skip:
        red = part.reshape((128, F))
    elif mode == 2:
        # Gather from a dense tile of our own: with attention_block_tkg's output buffer as the
        # source the collective takes ~2x longer (measured 9.4 vs 5 us, 86 vs 38 ring packets).
        src = nl.ndarray((128, F), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=src, src=part.reshape((128, F)))
        g = nl.ndarray((128, R * F), dtype=dtype, buffer=nl.sbuf)
        nccl.all_gather(dsts=[g], srcs=[src], replica_group=rg, collective_dim=1)
        acc = nl.ndarray((128, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=g[:, nl.ds(0, F)], data2=g[:, nl.ds(F, F)], op=nl.add)
        for r in range(2, R):
            nisa.tensor_tensor(dst=acc, data1=acc, data2=g[:, nl.ds(r * F, F)], op=nl.add)
        red = acc
    else:
        red = nl.ndarray((128, F), dtype=dtype, buffer=nl.sbuf)
        nccl.all_reduce(dsts=[red], srcs=[part.reshape((128, F))], op=nl.add, replica_group=rg)
    o = nl.ndarray((128, J, T), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=o.reshape((128, F)), data1=res.reshape((128, F)), data2=red, op=nl.add)
    return o


def _prefetch_attn_weights(W_qkv_l, W_out_l, H: int, c: int, n_prgs: int, tag: str = ""):
    """Issue this core's QKV / O-proj weight loads into fresh SBUF tensors (layer li + 1's weights,
    traced before layer l's MoE so the DMAs overlap it). Shapes and source views match what
    qkv_tkg / output_projection_tkg (transposed, auto-alloc) load themselves."""
    H1s = H // 128 // n_prgs
    I = W_qkv_l.shape[1]  # noqa: E741
    wq = nl.ndarray((128, 1, H1s, I), dtype=W_qkv_l.dtype, buffer=nl.sbuf, name=f"pre_wqkv_{tag}")
    # static DGE: the default lets the compiler pick software DGE for these (measured)
    nisa.dma_copy(
        dst=wq.select(dim=1, index=0),
        src=W_qkv_l.reshape_dim(dim=0, shape=(n_prgs, 128, H1s)).select(dim=0, index=c),
        dge_mode=nisa.dge_mode.none,
    )
    ND, _ = W_out_l.shape
    D = 128
    N = ND // D
    Hh = H // n_prgs
    wo = nl.ndarray((D, N, Hh), dtype=W_out_l.dtype, buffer=nl.sbuf, name=f"pre_wo_{tag}")
    w_shard = W_out_l.reshape((N, D, H)).reshape_dim(2, (n_prgs, Hh)).select(dim=2, index=c)
    nisa.dma_copy(dst=wo, src=w_shard.permute((1, 0, 2)), dge_mode=nisa.dge_mode.none)
    return {"qkv": wq, "wo": wo}


_SKIP_TLS = threading.local()


def _install_dma_skip() -> None:
    """Wrap nisa.dma_copy once: DMAs into a storage listed in the (thread-local) skip set are
    dropped. Thread-local because nki.multi_rank_simulate traces all ranks in one process."""
    if getattr(nisa.dma_copy, "_qwen3_omni_skip", False):
        return
    orig = nisa.dma_copy

    def dma_copy(*a, **kw):
        skip = getattr(_SKIP_TLS, "skip", None)
        if skip:
            dst = kw["dst"] if "dst" in kw else a[0]
            st = getattr(dst, "_storage", None)
            if st is not None and any(st is x for x in skip):
                return None
        return orig(*a, **kw)

    dma_copy._qwen3_omni_skip = True
    nisa.dma_copy = dma_copy


_install_dma_skip()


class _use_prefetched:
    """While tracing attention_block_tkg: hand its QKV / O-proj weight buffers out of ``pre``
    (matched by allocation name / shape) and drop the DMAs that would fill them."""

    def __init__(self, sbm, pre):
        self.sbm, self.pre = sbm, pre
        self.hits = set()

    def __enter__(self):
        if not self.pre:
            return self
        sbm, pre, hits = self.sbm, self.pre, self.hits
        self.orig_alloc = sbm.alloc_stack
        orig_alloc = self.orig_alloc

        def alloc_stack(shape, *a, **kw):
            name = kw.get("name") or ""
            wo = pre["wo"]
            if "qkv" not in hits and name.startswith("qkv_w_sb_block_"):
                hits.add("qkv")
                return pre["qkv"]
            if (
                "wo" not in hits
                and tuple(shape) == (wo.shape[0], wo.shape[1], wo.shape[2])
                and kw.get("dtype", a[0] if a else None) == wo.dtype
            ):
                hits.add("wo")
                return wo
            return orig_alloc(shape, *a, **kw)

        sbm.alloc_stack = alloc_stack
        self.saved_skip = getattr(_SKIP_TLS, "skip", None)
        _SKIP_TLS.skip = [t._storage for t in pre.values()]
        return self

    def __exit__(self, *exc):
        if self.pre:
            self.sbm.alloc_stack = self.orig_alloc
            _SKIP_TLS.skip = self.saved_skip
            if exc[0] is None:
                assert self.hits == {"qkv", "wo"}, (
                    f"prefetched attention weights not consumed: {self.hits}"
                )
        return False


def _store_half(dst_hbm, x, BxS: int, H: int, J: int, c: int, n_prgs: int):
    """HBM [BxS, H] half c <- x [P, J, T]."""
    nisa.dma_copy(
        dst=dst_hbm.reshape((BxS, H)).ap(
            pattern=[[J, 128], [1, J], [H, BxS]], offset=c * (H // n_prgs)
        ),
        src=x,
    )


def thinker_decode_body(
    X,
    cos,
    sin,
    active_blocks_table,
    attention_mask,
    pos_ids,
    kv_cache_update_idx,
    ep_offset,
    ln1_gamma,
    W_qkv,
    q_norm,
    k_norm,
    W_out,
    ln2_gamma,
    router_w,
    expert_gate_up,
    expert_down,
    K_caches,
    V_caches,
    shared_gate_up,
    shared_down,
    shared_gate_w,
    expert_gate_up_scale,
    expert_down_scale,
    replica_mesh,
    eps: float,
    softmax_scale: float,
    top_k: int,
    aux_layer: int,
    ar_mode: int = 0,
    moe_impl: int = 2,
    attn_ar: int = 1,
    mlp_ar: int = 1,
    sbuf_flow: int = 0,
    prefetch: int = 1,
    src_tag: int = 0,  # unused: see kernel_src_tag
    fp8_packed: bool = False,
    k_scale=None,
    v_scale=None,
):
    """Run ``len(K_caches)`` decoder layers; returns (hidden, aux_hidden).

    Args:
        X: [B, S, H] embedded input tokens (HBM).
        Per-layer arguments are length-L sequences (one tensor per layer):
        ln1_gamma: [1, H]; ln2_gamma: [1, H] fp32 RMSNorm weights.
        W_qkv: [H, (q_heads + 2 * kv_heads) * d] this rank's fused QKV.
        q_norm / k_norm: [d, 1] QK-norm weights.
        W_out: [q_heads * d, H] this rank's O-proj rows.
        router_w: [H, E] replicated router.
        expert_gate_up: [E_local, H, 2, I]; expert_down: [E_local, I, H].
        cos / sin: [d // 2, B, S] RoPE tables (M-RoPE already applied).
        active_blocks_table: [B, num_blocks] int32; attention_mask: [S, B, q_heads, S].
        pos_ids: [B, S] fp32; kv_cache_update_idx: [B, S] uint32.
        ep_offset: [128, 1] fp32, every row = ep_rank * E_local.
        K_caches / V_caches: per-layer [num_blocks, kv_heads, block, d] caches.
        replica_mesh: tuple of rank tuples for the TP (= EP) all-reduce.
        aux_layer: also return the hidden state after this many layers (0 = none).
        expert_gate_up_scale / expert_down_scale: optional per-layer FP8 dequant scales
            ([E_local, 2, I] / [E_local, H] fp32); the expert weights are then fp8 e4m3.
        shared_gate_up / shared_down / shared_gate_w: optional per-layer shared
            expert ([H, 2, Is_r], [Is_r, H], [H, 1]); with no router (empty
            ``router_w``) they form a dense SwiGLU MLP and the gate may be empty.
        attn_ar / mlp_ar: 0 skips the all-reduce after attention / MLP (replicated
            attention, or a fully replicated model such as the code predictor).
        active_blocks_table: None selects flat KV caches [B, kv_heads, S_max, d].
        moe_impl: 3 = ep_moe_v3 (activation-stationary, column-tiled; FP8 capable),
            2 = ep_moe_v2 (compacted expert loop, weight-stationary).
        ar_mode: (sbuf_flow) 2 = SBUF all-gather + local fp32 sum (fastest), otherwise
            SBUF-to-SBUF all_reduce. The HBM flow always uses nccl.all_reduce.
        sbuf_flow: keep the residual stream in SBUF (needs moe_impl=3, B*S <= 32).
        prefetch: (sbuf_flow) prefetch the next layer's attention / MoE-prologue weights.
        src_tag: ignored by the kernel; part of the compile-cache key (see kernel_src_tag).
    """
    B, S, H = X.shape
    BxS = B * S
    dtype = X.dtype
    L = len(K_caches)
    _, n_prgs, prg_id = get_verified_program_sharding_info("qwen3_omni_thinker_decode", (0, 1), 2)
    rg = nccl.ReplicaGroup([list(g) for g in replica_mesh])

    out = nl.ndarray((B, S, H), dtype=dtype, buffer=nl.shared_hbm)
    aux = nl.ndarray((B, S, H), dtype=dtype, buffer=nl.shared_hbm)

    cur = X
    e_reg = nisa.register_alloc() if (moe_impl in (2, 3) and router_w) else None
    moe_bufs = None
    if moe_impl == 3 and router_w:
        # expert weight buffers shared by all layers: zeroed once per step, not per layer
        Ic_l = expert_gate_up[0].shape[-1] // n_prgs
        moe_bufs = ep_moe_v3_buffers(
            H, Ic_l, BxS, expert_gate_up[0].dtype, bool(expert_gate_up_scale), e_reg=e_reg
        )
    if sbuf_flow:
        assert moe_impl == 3 and BxS <= 32 and H % (128 * n_prgs) == 0
        J = H // 128 // n_prgs
        R = len(replica_mesh[0])
        x = nl.ndarray((128, J, BxS), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x,
            src=X.reshape((BxS, H)).ap(
                pattern=[[J, 128], [1, J], [H, BxS]], offset=prg_id * (H // n_prgs)
            ),
        )
        use_pre = bool(prefetch)
        pre_next = (
            _prefetch_attn_weights(W_qkv[0], W_out[0], H, prg_id, n_prgs, tag="0")
            if use_pre
            else None
        )
        routed = bool(router_w)
        moe_consts = {}  # layer-invariant MoE constants, built in layer 0

        def _moe_pre(li):
            return (
                ep_moe_v3_preload(ln2_gamma[li], router_w[li] if routed else None, H, n_prgs)
                if prefetch
                else None
            )

        moe_pre_next = _moe_pre(0)
        for li in range(L):
            with _op_name_scope(f"L{li}_"):
                Xf = _full_from_half(x, BxS, J, prg_id, n_prgs, dtype)
                pre_l, pre_next = pre_next, None
                moe_pre_l, moe_pre_next = moe_pre_next, None
                if li + 1 < L:
                    # Next layer's static weights, issued before this layer's attention: its own weights
                    # are already resident, so the DMA queues are idle and the ~4.6 MB/core lands during
                    # the attention compute -- not during the all-gathers (measured: prefetch traffic
                    # in flight doubles the all-gather latency, 5 -> 10 us; the scheduler hoists these
                    # dependency-free DMAs regardless of where they sit after this point).
                    if use_pre:
                        pre_next = _prefetch_attn_weights(
                            W_qkv[li + 1], W_out[li + 1], H, prg_id, n_prgs, tag=str(li + 1)
                        )
                    moe_pre_next = _moe_pre(li + 1)
                attn_sbm = create_auto_alloc_manager(logger=get_logger("qwen3_omni_attn"))
                attn_sbm.set_name_prefix(f"L{li}_attn_")
                with _use_prefetched(attn_sbm, pre_l):
                    a = attention_block_tkg(
                        X=Xf,
                        X_hidden_dim_actual=H,
                        rmsnorm_X_enabled=True,
                        rmsnorm_X_eps=eps,
                        rmsnorm_X_gamma=ln1_gamma[li],
                        W_qkv=W_qkv[li],
                        bias_qkv=None,
                        quantization_type_qkv=QuantizationType.NONE,
                        weight_dequant_scale_qkv=None,
                        input_dequant_scale_qkv=None,
                        rmsnorm_QK_pre_rope_enabled=True,
                        rmsnorm_QK_pre_rope_eps=eps,
                        rmsnorm_QK_pre_rope_W_Q=q_norm[li],
                        rmsnorm_QK_pre_rope_W_K=k_norm[li],
                        cos=cos,
                        sin=sin,
                        rope_contiguous_layout=True,
                        rmsnorm_QK_post_rope_enabled=False,
                        rmsnorm_QK_post_rope_eps=eps,
                        rmsnorm_QK_post_rope_W_Q=None,
                        rmsnorm_QK_post_rope_W_K=None,
                        K_cache_transposed=False,
                        active_blocks_table=active_blocks_table,
                        K_cache=K_caches[li],
                        V_cache=V_caches[li],
                        fp8_packed=fp8_packed,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        attention_mask=attention_mask,
                        sink=None,
                        update_cache=True,
                        kv_cache_update_idx=kv_cache_update_idx,
                        W_out=W_out[li],
                        bias_out=None,
                        quantization_type_out=QuantizationType.NONE,
                        weight_dequant_scale_out=None,
                        input_dequant_scale_out=None,
                        transposed_out=True,
                        out_in_sb=True,
                        softmax_scale=softmax_scale,
                        pos_ids=pos_ids,
                        S_ctx=(K_caches[li].shape[2] if active_blocks_table is None else None),
                        sbm=attn_sbm,
                    )[0]
                h = _ar_add_sb(x, a, BxS, J, dtype, rg, ar_mode, R, skip=not attn_ar)
                Hf = _full_from_half(h, BxS, J, prg_id, n_prgs, dtype)
                m = ep_moe_v3_body(
                    None,
                    ln2_gamma[li],
                    router_w[li] if routed else None,
                    expert_gate_up[li] if routed else None,
                    expert_down[li] if routed else None,
                    ep_offset,
                    top_k,
                    eps,
                    e_reg=e_reg,
                    shared_gate_up=shared_gate_up[li] if shared_gate_up else None,
                    shared_down=shared_down[li] if shared_down else None,
                    shared_gate_w=shared_gate_w[li] if shared_gate_w else None,
                    gate_up_scale=expert_gate_up_scale[li]
                    if (routed and expert_gate_up_scale)
                    else None,
                    down_scale=expert_down_scale[li] if (routed and expert_down_scale) else None,
                    moe_bufs=moe_bufs,
                    x_sb_in=Hf,
                    out_att=True,
                    pre_moe=moe_pre_l,
                    consts=moe_consts,
                )
                x = _ar_add_sb(h, m, BxS, J, dtype, rg, ar_mode, R, skip=not mlp_ar)
                if aux_layer > 0 and li == aux_layer - 1:
                    _store_half(aux, x, BxS, H, J, prg_id, n_prgs)
        _store_half(out, x, BxS, H, J, prg_id, n_prgs)
        return out, aux

    for li in range(L):
        with _op_name_scope(f"L{li}_"):
            # ---- attention (TP) ----
            # Every inlined layer needs its own SBUF name prefix: the compiler
            # rejects duplicate op names across the kernel.
            attn_sbm = create_auto_alloc_manager(logger=get_logger("qwen3_omni_attn"))
            attn_sbm.set_name_prefix(f"L{li}_attn_")
            attn = attention_block_tkg(
                X=cur,
                X_hidden_dim_actual=H,
                rmsnorm_X_enabled=True,
                rmsnorm_X_eps=eps,
                rmsnorm_X_gamma=ln1_gamma[li],
                W_qkv=W_qkv[li],
                bias_qkv=None,
                quantization_type_qkv=QuantizationType.NONE,
                weight_dequant_scale_qkv=None,
                input_dequant_scale_qkv=None,
                rmsnorm_QK_pre_rope_enabled=True,
                rmsnorm_QK_pre_rope_eps=eps,
                rmsnorm_QK_pre_rope_W_Q=q_norm[li],
                rmsnorm_QK_pre_rope_W_K=k_norm[li],
                cos=cos,
                sin=sin,
                rope_contiguous_layout=True,
                rmsnorm_QK_post_rope_enabled=False,
                rmsnorm_QK_post_rope_eps=eps,
                rmsnorm_QK_post_rope_W_Q=None,
                rmsnorm_QK_post_rope_W_K=None,
                K_cache_transposed=False,
                active_blocks_table=active_blocks_table,
                K_cache=K_caches[li],
                V_cache=V_caches[li],
                fp8_packed=fp8_packed,
                k_scale=k_scale,
                v_scale=v_scale,
                attention_mask=attention_mask,
                sink=None,
                update_cache=True,
                kv_cache_update_idx=kv_cache_update_idx,
                W_out=W_out[li],
                bias_out=None,
                quantization_type_out=QuantizationType.NONE,
                weight_dequant_scale_out=None,
                input_dequant_scale_out=None,
                transposed_out=False,
                out_in_sb=False,
                softmax_scale=softmax_scale,
                pos_ids=pos_ids,
                S_ctx=(K_caches[li].shape[2] if active_blocks_table is None else None),
                sbm=attn_sbm,
            )[0]
            if n_prgs > 1:
                nisa.core_barrier(data=attn, cores=(0, 1))
            h = nl.ndarray((B, S, H), dtype=dtype, buffer=nl.shared_hbm)
            if not attn_ar:
                _residual_add(h, cur, attn, BxS, H, dtype, prg_id, n_prgs)
            else:
                attn_red = nl.ndarray((BxS, H), dtype=dtype, buffer=nl.shared_hbm)
                nccl.all_reduce(
                    dsts=[attn_red], srcs=[attn.reshape((BxS, H))], op=nl.add, replica_group=rg
                )
                _residual_add(h, cur, attn_red, BxS, H, dtype, prg_id, n_prgs)
            if n_prgs > 1:
                nisa.core_barrier(data=h, cores=(0, 1))

            # ---- MoE (EP) ----
            routed = bool(router_w)
            moe_body = ep_moe_v3_body if moe_impl == 3 else ep_moe_v2_body
            moe = moe_body(
                h,
                ln2_gamma[li],
                router_w[li] if routed else None,
                expert_gate_up[li] if routed else None,
                expert_down[li] if routed else None,
                ep_offset,
                top_k,
                eps,
                e_reg=e_reg,
                shared_gate_up=shared_gate_up[li] if shared_gate_up else None,
                shared_down=shared_down[li] if shared_down else None,
                shared_gate_w=shared_gate_w[li] if shared_gate_w else None,
                gate_up_scale=expert_gate_up_scale[li]
                if (routed and expert_gate_up_scale)
                else None,
                down_scale=expert_down_scale[li] if (routed and expert_down_scale) else None,
                **({"moe_bufs": moe_bufs} if moe_impl == 3 else {}),
            )
            if n_prgs > 1:
                nisa.core_barrier(data=moe, cores=(0, 1))
            nxt = out if li == L - 1 else nl.ndarray((B, S, H), dtype=dtype, buffer=nl.shared_hbm)
            if not mlp_ar:
                _residual_add(nxt, h, moe, BxS, H, dtype, prg_id, n_prgs)
            else:
                moe_red = nl.ndarray((BxS, H), dtype=dtype, buffer=nl.shared_hbm)
                nccl.all_reduce(dsts=[moe_red], srcs=[moe], op=nl.add, replica_group=rg)
                _residual_add(nxt, h, moe_red, BxS, H, dtype, prg_id, n_prgs)
            if n_prgs > 1:
                nisa.core_barrier(data=nxt, cores=(0, 1))
            if aux_layer > 0 and li == aux_layer - 1:
                _hbm_copy_half(aux, nxt, BxS, H, dtype, prg_id, n_prgs)
            cur = nxt

    return out, aux


# ---------------------------------------------------------------------------
# Entry point with explicit per-layer cache parameters.
# ---------------------------------------------------------------------------

_SHARED_PARAMS = (
    "X",
    "cos",
    "sin",
    "active_blocks_table",
    "attention_mask",
    "pos_ids",
    "kv_cache_update_idx",
    "ep_offset",
)
# One kernel parameter per layer for each of these (``{name}_{layer}``). The
# runner allocates every layer's KV cache and weights separately; stacking the
# experts would duplicate 14.5 GB per rank and exceed 2**32 elements.
LAYER_PARAMS = (
    "ln1_gamma",
    "W_qkv",
    "q_norm",
    "k_norm",
    "W_out",
    "ln2_gamma",
    "router_w",
    "expert_gate_up",
    "expert_down",
    "K_cache",
    "V_cache",
    "shared_gate_up",
    "shared_down",
    "shared_gate_w",
    "expert_gate_up_scale",  # FP8 experts: [E_local, 2, I] fp32 per-channel dequant scales
    "expert_down_scale",  # FP8 experts: [E_local, H] fp32
)
# FP8 KV cache (kv_cache_dtype fp8): [1, 1] quantization multipliers, None = bf16 KV
_OPT_PARAMS = ("k_scale", "v_scale")
_STATIC_PARAMS = (
    ("replica_mesh", "((0, 1, 2, 3),)"),
    ("eps", "1e-6"),
    ("softmax_scale", "1.0"),
    ("top_k", "8"),
    ("aux_layer", "0"),
    ("ar_mode", "0"),
    ("moe_impl", "2"),
    ("attn_ar", "1"),
    ("mlp_ar", "1"),
    ("sbuf_flow", "0"),
    ("prefetch", "1"),
    ("src_tag", "0"),
    ("fp8_packed", "False"),
)


def kernel_src_tag() -> int:
    """CRC of this kernel package's sources.

    Pass it as ``src_tag``: libtorch_neuronx_lite caches compiled graphs (AOTAutograd +
    native NEFF key index) on the FX graph, where an NKI kernel is only a function name, so
    a source-only kernel change would otherwise silently reuse the previous NEFF."""
    import glob
    import zlib

    crc = 0
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        with open(f, "rb") as fh:
            crc = zlib.crc32(fh.read(), crc)
    return crc & 0x7FFFFFFF


KERNEL_SRC_TAG = kernel_src_tag()  # computed at import: call sites run under torch.compile


def layer_kwargs(per_layer: dict) -> dict:
    """``{name: [t_0, ..., t_{L-1}]}`` -> ``{f"{name}_{li}": t_l}`` kernel kwargs."""
    out = {}
    for name in LAYER_PARAMS:
        for li, t in enumerate(per_layer.get(name, ())):
            out[f"{name}_{li}"] = t
    return out


def _build_entry():
    layer_names = {n: [f"{n}_{i}" for i in range(MAX_LAYERS)] for n in LAYER_PARAMS}
    params = (
        list(_SHARED_PARAMS)
        + [f"{x}=None" for n in LAYER_PARAMS for x in layer_names[n]]
        + [f"{n}=None" for n in _OPT_PARAMS]
        + [f"{n}={d}" for n, d in _STATIC_PARAMS]
    )
    lines = [f"def qwen3_omni_thinker_decode({', '.join(params)}):"]
    for n in LAYER_PARAMS:
        lines.append(f"    {n} = [t for t in ({', '.join(layer_names[n])},) if t is not None]")
    shared = ", ".join(_SHARED_PARAMS)
    lists = ", ".join(LAYER_PARAMS)
    statics = ", ".join(f"{n}={n}" for n, _ in _STATIC_PARAMS)
    opts = ", ".join(f"{n}={n}" for n in _OPT_PARAMS)
    lines.append(f"    return thinker_decode_body({shared}, {lists}, {statics}, {opts})")
    src = "\n".join(lines) + "\n"
    filename = "<qwen3_omni_thinker_decode_entry>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    ns = {"thinker_decode_body": thinker_decode_body}
    exec(compile(src, filename, "exec"), ns)
    fn = ns["qwen3_omni_thinker_decode"]
    fn.__module__ = __name__
    return fn


qwen3_omni_thinker_decode_func = _build_entry()
qwen3_omni_thinker_decode = nki.jit(qwen3_omni_thinker_decode_func)
