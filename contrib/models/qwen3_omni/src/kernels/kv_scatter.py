# SPDX-License-Identifier: Apache-2.0
"""Paged FP8 KV write for the talker prefill, with K's RMSNorm, rotary embedding and FP8
cast fused in.

K: one SBUF partition per token pair (2i, 2i + 1). The raw K rows (the QKV matmul output)
are normalized, rotated and cast per token and written straight into the packed-pair layout
[d, 2] (even token in lane 0); each (pair, head) run of 2d bytes is stored with one
indirect DMA per 128 pairs. V (already FP8): whole (block, head) rows, gathered with one
strided DMA into SBUF and stored with one indirect DMA per 128 rows. Tiles split across the
LNC cores.

Why a kernel: the compiler's lowering of the equivalent ``index_put_`` of the packed pairs
depends on the rest of the graph. In some graphs it folded the pair transpose into the
scatter, issuing one indirect DMA per d element (~128x the bytes) with a semaphore wait on
every repeated slot: a 2048-row chunk took 0.14 s, and 1.1 s when its padding rows shared
the scratch slot. K's norm and rotation are fused because a kernel fed the finished FP8 K
made the compiler lay out that norm with d on partitions (cross-partition reductions and
transposes: +0.5-0.9 ms per layer on a 2048-4096-row chunk).

The caches are written in place and not returned: returning them as aliased outputs made
the graph copy the whole pool per layer (GBs per prefill). The returned zero row, added
to a later input by the caller, keeps the write live and orders later reads after it.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128


def _write_k(k_cache, k_raw, k_w, cos, sin, k_idx, n: int, eps: float, fp8_max: float, c, n_prgs):
    """k_cache [R, 2d] pair rows <- K pairs: rows k_idx[p, h] get pair p of head h."""
    S, nd = k_raw.shape
    d = nd // n
    h2 = d // 2
    f32 = nl.float32
    w = nl.ndarray((P, d), dtype=k_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=k_w.ap(pattern=[[0, P], [1, d]], offset=0))
    zero = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    eps_t = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps_t, value=eps)
    for t in range(c, (S // 2 + P - 1) // P, n_prgs):
        p0 = t * P
        sz = min(P, S // 2 - p0)
        i = nl.ndarray((P, n), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=i[0:sz, :], src=k_idx[p0 : p0 + sz, :])
        x = nl.ndarray((P, 2 * nd), dtype=k_raw.dtype, buffer=nl.sbuf)  # [pair, lane, head, d]
        nisa.dma_copy(
            dst=x[0:sz, :], src=k_raw.ap(pattern=[[2 * nd, sz], [1, 2 * nd]], offset=p0 * 2 * nd)
        )
        cs = nl.ndarray((P, 2 * d), dtype=f32, buffer=nl.sbuf)  # [pair, lane, d]
        sn = nl.ndarray((P, 2 * d), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=cs[0:sz, :], src=cos.ap(pattern=[[2 * d, sz], [1, 2 * d]], offset=p0 * 2 * d)
        )
        nisa.dma_copy(
            dst=sn[0:sz, :], src=sin.ap(pattern=[[2 * d, sz], [1, 2 * d]], offset=p0 * 2 * d)
        )
        # rstd per (lane, head): rsqrt(mean(x^2) + eps)
        ss = nl.ndarray((P, 2 * n), dtype=f32, buffer=nl.sbuf)
        sq = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
        for j in range(2 * n):
            nisa.activation_reduce(
                dst=sq[0:sz, :],
                op=nl.square,
                data=x[0:sz, j * d : (j + 1) * d],
                reduce_op=nl.add,
                reduce_res=ss[0:sz, j : j + 1],
                bias=zero[0:sz, 0:1],
                scale=1.0,
            )
        nisa.activation(
            dst=ss[0:sz, :], op=nl.rsqrt, data=ss[0:sz, :], bias=eps_t[0:sz, 0:1], scale=1.0 / d
        )
        y = nl.ndarray((P, nd * 2), dtype=k_cache.dtype, buffer=nl.sbuf)  # [pair, head, d, lane]
        for lane in range(2):
            c_l = cs[0:sz, lane * d : (lane + 1) * d]
            for h in range(n):
                j = lane * n + h
                # HF RMSNorm: normalize in fp32, cast to bf16, scale by the bf16 weight.
                xn = nl.ndarray((P, d), dtype=k_raw.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=xn[0:sz, :],
                    data=x[0:sz, j * d : (j + 1) * d],
                    op0=nl.multiply,
                    operand0=ss[0:sz, j : j + 1],
                )
                kn = nl.ndarray((P, d), dtype=k_raw.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=kn[0:sz, :], data1=xn[0:sz, :], data2=w[0:sz, :], op=nl.multiply
                )
                # rotate-half rope in fp32: [x1, x2] * cos + [-x2, x1] * sin
                s0 = lane * d
                r = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                tmp = nl.ndarray((P, h2), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r[0:sz, :], data1=kn[0:sz, :], data2=c_l, op=nl.multiply)
                nisa.tensor_tensor(
                    dst=tmp[0:sz, :],
                    data1=kn[0:sz, h2:d],
                    data2=sn[0:sz, s0 : s0 + h2],
                    op=nl.multiply,
                )
                nisa.tensor_tensor(
                    dst=r[0:sz, 0:h2], data1=r[0:sz, 0:h2], data2=tmp[0:sz, :], op=nl.subtract
                )
                nisa.tensor_tensor(
                    dst=tmp[0:sz, :],
                    data1=kn[0:sz, 0:h2],
                    data2=sn[0:sz, s0 + h2 : s0 + d],
                    op=nl.multiply,
                )
                nisa.tensor_tensor(
                    dst=r[0:sz, h2:d], data1=r[0:sz, h2:d], data2=tmp[0:sz, :], op=nl.add
                )
                rb = nl.ndarray((P, d), dtype=k_raw.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=rb[0:sz, :], src=r[0:sz, :])
                # clamp, cast to FP8, interleave into lane ``lane`` of head h's [d, 2] run
                nisa.tensor_scalar(
                    dst=y.ap(pattern=[[nd * 2, sz], [2, d]], offset=h * 2 * d + lane),
                    data=rb[0:sz, :],
                    op0=nl.minimum,
                    operand0=fp8_max,
                    op1=nl.maximum,
                    operand1=-fp8_max,
                )
        for h in range(n):
            nisa.dma_copy(
                dst=k_cache.ap(
                    pattern=[[2 * d, sz], [1, 2 * d]],
                    offset=0,
                    vector_offset=i.ap(pattern=[[n, sz], [1, 1]], offset=h),
                    indirect_dim=0,
                ),
                src=y[0:sz, h * 2 * d : (h + 1) * 2 * d],
                dge_mode=nisa.dge_mode.swdge,
            )


def _write_v(v_cache, v8, v_idx, n: int, T: int, c, n_prgs):
    """v_cache [R, T * d] rows <- v8 [G * T, n * d] token groups: row v_idx[h * G + g] gets
    tokens [g * T, (g + 1) * T) of head h (a DMA gather of T strided d-element runs)."""
    GT, nd = v8.shape
    d = nd // n
    G = GT // T
    for h in range(n):
        for t in range(c, (G + P - 1) // P, n_prgs):
            g0 = t * P
            sz = min(P, G - g0)
            i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=i[0:sz, 0:1], src=v_idx[h * G + g0 : h * G + g0 + sz, 0:1])
            x = nl.ndarray((P, T * d), dtype=v8.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x[0:sz, :],
                src=v8.ap(pattern=[[T * nd, sz], [nd, T], [1, d]], offset=g0 * T * nd + h * d),
            )
            nisa.dma_copy(
                dst=v_cache.ap(
                    pattern=[[T * d, sz], [1, T * d]],
                    offset=0,
                    vector_offset=i.ap(pattern=[[1, sz], [1, 1]], offset=0),
                    indirect_dim=0,
                ),
                src=x[0:sz, :],
                dge_mode=nisa.dge_mode.swdge,
            )


@nki.jit
def kv_scatter(
    k_cache, v_cache, k_raw, k_w, cos, sin, k_idx, v8, v_idx, n_kv: int, eps: float, fp8_max: float
):
    """Talker prefill KV write (caches written in place).

    k_cache: viewed as [blocks * n * BLOCK/2, 2d] pair rows; v_cache: [blocks * n, BLOCK * d]
    (block b of head h = row b * n + h). k_raw [S, n * d] bf16: K before its RMSNorm;
    k_w [1, d] bf16 norm weight; cos / sin [S, d] fp32; k_idx [S/2, n] int32 pair rows;
    v8 [S, n * d] in the cache dtype; v_idx [n * S/BLOCK, 1] int32 (head-major) block rows;
    S a multiple of BLOCK with row 0 at a block start. K = clamp(rope(rms_norm(k_raw)),
    +-fp8_max) in the cache dtype. Returns a [1, d] bf16 zero row for the caller to add to
    a later input (orders the write, keeps it live)."""
    _, n_prgs, c = get_verified_program_sharding_info("kv_scatter", (0, 1), 2)
    S, nd = v8.shape
    d = nd // n_kv
    dep = nl.ndarray((1, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    _write_k(k_cache, k_raw, k_w, cos, sin, k_idx, n_kv, eps, fp8_max, c, n_prgs)
    _write_v(v_cache, v8, v_idx, n_kv, S // (v_idx.shape[0] // n_kv), c, n_prgs)
    if c == 0:
        z = nl.ndarray((1, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=z, value=0.0)
        nisa.dma_copy(dst=dep, src=z)
    return dep


@nki.jit
def kv_scatter_test(
    k_cache, v_cache, k_raw, k_w, cos, sin, k_idx, v8, v_idx, n_kv: int, eps: float, fp8_max: float
):
    """Test entry (simulator): copies of the 2-D caches with the rows written (all on
    program 0, so the copy precedes every write)."""
    _, n_prgs, c = get_verified_program_sharding_info("kv_scatter", (0, 1), 2)
    k_out = nl.ndarray(k_cache.shape, dtype=k_cache.dtype, buffer=nl.shared_hbm)
    v_out = nl.ndarray(v_cache.shape, dtype=v_cache.dtype, buffer=nl.shared_hbm)
    if c == 0:
        nisa.dma_copy(dst=k_out, src=k_cache)
        nisa.dma_copy(dst=v_out, src=v_cache)
        T = v8.shape[0] // (v_idx.shape[0] // n_kv)
        _write_k(k_out, k_raw, k_w, cos, sin, k_idx, n_kv, eps, fp8_max, 0, 1)
        _write_v(v_out, v8, v_idx, n_kv, T, 0, 1)
    return k_out, v_out
