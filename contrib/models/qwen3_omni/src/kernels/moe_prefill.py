# SPDX-License-Identifier: Apache-2.0
"""Thinker prefill MoE (EP rank, local experts) with FP8 weights used directly by the PE.

nkilib's ``bwmm_shard_on_I`` (the FP8 prefill path) upcasts every block's expert weights to
bf16 on DVE/Pool and splits each block's intermediate dim across the two cores, then
reduces the halves: at Qwen3-Omni sizes (32 local experts, ~90 tokens per expert at 1.4k
tokens) it runs ~60 us per 256-token block, DVE/Pool-bound. Here:

* 128-token blocks: half the padding of the 256-token minimum of shard_on_I, since an expert
  gets ~90 tokens;
* W8A16: the FP8 weights are the moving operand of the matmuls against bf16 token tiles (no
  weight upcast); the per-channel scales are applied when PSUM is evicted;
* blocks alternate between the two cores (block b on core b % 2); each core accumulates into
  its own [T, H] partial with DMA scatter read-modify-write (``dma_compute``, fp32 add; no
  per-block cross-core reduction); at the end the DMA engines add core 1's partial into core
  0's (rows [0, T) of the output are the result);
* ``static_blocks`` blocks are unrolled (weights of the next block load during the current
  one); blocks past that run in a dynamic tail loop (``tail_cnt`` iterations per core).

* the token -> expert slot mapping is built in the kernel (GpSimd nonzero_with_count) instead
  of nkilib ``build_blockwise_mapping``.

Inputs of moe_prefill_w8m (EL local experts, N blocks of 128 token slots, N even):
    hidden    [T, H] bf16           post-norm, all-gathered tokens
    aff_t     [EL, T] f32           routing weights of the local experts (0: not routed / padding)
    gate_up   [EL, H, 2, I] fp8     gate | up
    down      [EL, I, H] fp8
    gu_scale  [EL, 1, 2 * I] f32    per-output-channel dequant scales
    d_scale   [EL, 1, H] f32
    blk_tab   [N, 2] int32          per block (expert, list row); EL = empty block (loads skipped)
    tail_cnt  [1, 2] int32          dynamic-tail iterations of core 0 / core 1; must be EQUAL
                                    (ceil((n_real - static_blocks) / 2)): different trip counts
                                    on the two cores hang; blocks past n_real are empty (no-ops)
    src_tag   compile-cache key only (see thinker_decode_megakernel.kernel_src_tag)
Output: [2 * T, H] bf16; rows [0, T) = the MoE output (rows [T, 2T): core 1's partial).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
FMAX = 512  # fp32 PSUM bank width


def _block(
    hidden,
    gate_up,
    down,
    gu_scale,
    d_scale,
    lists,
    out,
    bufs,
    c,
    T,
    row_off: int,
    reg_i=None,
    tab_off=None,
):
    """One 128-slot block of core c: block pair row_off (static) or row_off + reg_i (dynamic).
    lists=(tab2, lidx, lflat, aff_flat): tab2 rows = block pairs [e0, off0, e1, off1]; the slots
    of a block are row off of lidx / lflat [rows, 128] (per-expert compacted token ids / flat
    indices into aff_flat)."""
    f32, bf = nl.float32, nl.bfloat16
    _, H = hidden.shape
    EL, I, _ = down.shape  # noqa: E741
    KT, MT = H // P, I // P
    oob = nisa.oob_mode.skip
    so = {} if reg_i is None else {"scalar_offset": reg_i, "indirect_dim": 0}

    # ---- slot -> token ids / affinities, block -> expert
    # leading count-1 dim = the block-pair stride (what a dynamic scalar_offset steps)
    ids = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    aff = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    reg = bufs["reg"]
    tab2, lidx, laff, aff_flat = lists
    ts = tab2.shape[1]  # row stride: 4 (one block pair per row) or 8 (two pairs, unrolled tail)
    t0 = row_off * ts if tab_off is None else tab_off
    eid, offt = bufs["id"], bufs["off"]
    nisa.dma_copy(dst=eid, src=tab2.ap(pattern=[[ts, 1], [1, 1], [1, 1]], offset=t0 + 2 * c, **so))
    nisa.dma_copy(
        dst=offt, src=tab2.ap(pattern=[[ts, 1], [1, 1], [1, 1]], offset=t0 + 2 * c + 1, **so)
    )
    nisa.register_load(dst=reg, src=eid)
    roff = bufs["reg_off"]
    nisa.register_load(dst=roff, src=offt)
    # the dynamic index is bounds-checked against dim 0: index 128-entry rows
    lo = {"scalar_offset": roff, "indirect_dim": 0}
    nisa.dma_copy(dst=ids, src=lidx.ap(pattern=[[P, 1], [1, P], [1, 1]], offset=0, **lo))
    # laff holds flat indices e * T + t into aff_t: gather the block's 128 weights
    fi = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fi, src=laff.ap(pattern=[[P, 1], [1, P], [1, 1]], offset=0, **lo))
    nisa.memset(dst=aff, value=0.0)
    nisa.dma_copy(
        dst=aff,
        src=aff_flat.ap([[1, P], [1, 1]], offset=0, vector_offset=fi, indirect_dim=0),
        oob_mode=oob,
    )

    # ---- expert weights + scales (skipped for the empty-block id EL)
    wg, wd, sg, sd = bufs["g"], bufs["d"], bufs["sg"], bufs["sd"]
    GU_E, DN_E = H * 2 * I, I * H
    for kq in range(4):  # gate_up rows h = k * 128 + p: 4 DMAs of KT/4 k-tiles
        k0, nk = kq * (KT // 4), KT // 4
        nisa.dma_copy(
            dst=wg[:, k0 : k0 + nk, :],
            src=gate_up.ap(
                pattern=[[GU_E, 1], [2 * I, P], [P * 2 * I, nk], [1, 2 * I]],
                offset=k0 * P * 2 * I,
                scalar_offset=reg,
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
            engine=(nisa.engine.sync, nisa.engine.scalar)[kq % 2],
            oob_mode=oob,
        )
    nisa.dma_copy(
        dst=wd,
        src=down.ap(
            pattern=[[DN_E, 1], [H, P], [P * H, MT], [1, H]],
            offset=0,
            scalar_offset=reg,
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.sync,
        oob_mode=oob,
    )
    unit = bufs["unit"]  # bf16 weights: no dequant scales
    if not unit:
        # per-channel scales broadcast to the 128 partitions by a partition-stride-0 DMA from HBM
        # (1.8 MB per block): PE broadcasts (ones[1, P] x row, fp32) took ~20% of the PE time
        for src, n, dst in ((gu_scale, 2 * I, sg), (d_scale, H, sd)):
            nisa.dma_copy(
                dst=dst[:, 0:n],
                src=src.ap(
                    pattern=[[n, 1], [0, P], [1, n]], offset=0, scalar_offset=reg, indirect_dim=0
                ),
                oob_mode=oob,
            )

    # ---- gather the block's token rows, transpose to [h (k-tiles), tokens]
    xb = nl.ndarray((P, H), dtype=bf, buffer=nl.sbuf)
    nisa.memset(dst=xb, value=0.0)
    nisa.dma_copy(
        dst=xb,
        src=hidden.ap([[H, P], [1, H]], offset=0, vector_offset=ids, indirect_dim=0),
        oob_mode=oob,
    )
    xT = nl.ndarray((P, KT, P), dtype=bf, buffer=nl.sbuf)
    for kq in range(KT // 4):
        tp = nl.ndarray((P, 4, P), dtype=bf, buffer=nl.psum)
        for j in range(4):
            k = kq * 4 + j
            nisa.nc_transpose(dst=tp[:, j, :], data=xb[:, k * P : (k + 1) * P])
        nisa.tensor_copy(dst=xT[:, kq * 4 : kq * 4 + 4, :], src=tp)

    # ---- gate | up: [tokens, 2I] in PSUM, the (FP8 or bf16) weights as the moving operand
    NG = -(-2 * I // FMAX)
    gw = [min(FMAX, 2 * I - j * FMAX) for j in range(NG)]  # the last bank may be partial
    ps = [nl.ndarray((P, FMAX), dtype=f32, buffer=nl.psum) for _ in range(NG)]
    for k in range(KT):
        for j in range(NG):
            nisa.nc_matmul(
                dst=ps[j][:, 0 : gw[j]],
                stationary=xT[:, k, :],
                moving=wg[:, k, j * FMAX : j * FMAX + gw[j]],
                accumulate=(k > 0),
            )
    # dequant on eviction; act = silu(g * sg) * (u * su), [tokens, I]
    g = nl.ndarray((P, I), dtype=f32, buffer=nl.sbuf)
    u = nl.ndarray((P, I), dtype=f32, buffer=nl.sbuf)
    for j in range(NG):
        for lo, hi, dst, o in ((0, I, g, 0), (I, 2 * I, u, I)):
            a, b = max(lo, j * FMAX), min(hi, (j + 1) * FMAX)
            if a >= b:
                continue
            if unit:
                nisa.tensor_copy(
                    dst=dst[:, a - o : b - o], src=ps[j][:, a - j * FMAX : b - j * FMAX]
                )
                continue
            nisa.tensor_tensor(
                dst=dst[:, a - o : b - o],
                data1=ps[j][:, a - j * FMAX : b - j * FMAX],
                data2=sg[:, a:b],
                op=nl.multiply,
            )
    nisa.activation(dst=g, op=nl.silu, data=g)
    act = nl.ndarray((P, I), dtype=bf, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=act, data1=g, data2=u, op=nl.multiply)
    # [tokens, I] -> [i (MT tiles), tokens]
    actT = nl.ndarray((P, MT, P), dtype=bf, buffer=nl.sbuf)
    tpa = nl.ndarray((P, MT, P), dtype=bf, buffer=nl.psum)
    for m in range(MT):
        nisa.nc_transpose(dst=tpa[:, m, :], data=act[:, m * P : (m + 1) * P])
    nisa.tensor_copy(dst=actT, src=tpa)

    # ---- down: [tokens, H] (4 banks), then out[c][tokens] += aff * sd * down
    ND = H // FMAX
    pd = [nl.ndarray((P, FMAX), dtype=f32, buffer=nl.psum) for _ in range(ND)]
    for m in range(MT):
        for j in range(ND):
            nisa.nc_matmul(
                dst=pd[j],
                stationary=actT[:, m, :],
                moving=wd[:, m, j * FMAX : (j + 1) * FMAX],
                accumulate=(m > 0),
            )
    # scatter read-modify-write in the DMA engine: out[c][ids] += y (fp32 add); the ids of a block
    # are unique (one slot per token and expert), padding (-1) is skipped. y stays f32: rounding it
    # to bf16 first would round twice (the greedy text then differs from the reference on a
    # near-tie token)
    y = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    for j in range(ND):
        if unit:
            nisa.tensor_scalar(
                dst=y[:, j * FMAX : (j + 1) * FMAX], data=pd[j], op0=nl.multiply, operand0=aff
            )
            continue
        nisa.scalar_tensor_tensor(
            dst=y[:, j * FMAX : (j + 1) * FMAX],
            data=pd[j],
            op0=nl.multiply,
            operand0=aff,
            op1=nl.multiply,
            operand1=sd[:, j * FMAX : (j + 1) * FMAX],
        )
    dst = out.ap([[H, P], [1, H]], offset=c * T * H, vector_offset=ids, indirect_dim=0)
    nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add, oob_mode=oob)


@nki.jit
def moe_prefill_w8m(
    hidden,
    aff_t,
    gate_up,
    down,
    gu_scale,
    d_scale,
    blk_tab,
    tail_cnt,
    static_blocks: int = 32,
    src_tag: int = 0,
    unit_scale: bool = False,
    tail_unroll: int = 1,
):
    """In-kernel slot mapping. aff_t [EL, T] f32: the local experts' routing weights (0 = not
    routed / padding). blk_tab [N, 2] int32: per block (expert, list row e * T / 128 + j) for
    block j of expert e; empty blocks: (EL, EL * T / 128) -> weight loads skipped, slots -1.

    Each core compacts every expert's column with GpSimd nonzero_with_count (8 experts per
    instruction: one per GpSimd core, partitions 0, 16, .., 112) into token-id / flat-index lists
    in its private HBM (row EL = padding: -1); a block then reads 128 contiguous
    list entries. Replaces build_blockwise_mapping (find_nonzero + indexed_flatten kernels)."""
    T, H = hidden.shape
    EL = aff_t.shape[0]
    N = blk_tab.shape[0]
    f32, i32 = nl.float32, nl.int32
    G = 8  # GpSimd cores
    assert EL % G == 0
    lidx = nl.ndarray((EL + 1, T), dtype=i32, buffer=nl.private_hbm)
    lflat = nl.ndarray((EL + 1, T), dtype=i32, buffer=nl.private_hbm)
    inp = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    idx = nl.ndarray((P, T + 1), dtype=i32, buffer=nl.sbuf)
    fl = nl.ndarray((P, T), dtype=i32, buffer=nl.sbuf)
    ecol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # ALU math is f32: exact below 2**24
    nisa.memset(dst=inp, value=0.0)
    nisa.memset(dst=idx, value=0)
    for r in range(EL // G):
        for k in range(G):
            nisa.dma_copy(dst=inp[16 * k : 16 * k + 1, :], src=aff_t[r * G + k : r * G + k + 1, :])
        # partition 16 k: (r * G + k) * T (compute engines cannot start at partition 16)
        nisa.iota(dst=ecol, pattern=[[0, 1]], offset=r * G * T, channel_multiplier=T // 16)
        nisa.nonzero_with_count(dst=idx, src=inp, index_offset=0, padding_val=-1)
        # flat index e * T + t of each list entry in aff_t (padding entries: their token id -1
        # skips the slot, the weight is unused)
        nisa.tensor_scalar(dst=fl, data=idx[:, 0:T], op0=nl.add, operand0=ecol)
        for k in range(G):
            nisa.dma_copy(dst=lidx[r * G + k : r * G + k + 1, :], src=idx[16 * k : 16 * k + 1, 0:T])
            nisa.dma_copy(dst=lflat[r * G + k : r * G + k + 1, :], src=fl[16 * k : 16 * k + 1, :])
    pad_i = nl.ndarray((1, T), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pad_i, value=-1)
    nisa.dma_copy(dst=lidx[EL : EL + 1, :], src=pad_i)
    nisa.dma_copy(dst=lflat[EL : EL + 1, :], src=pad_i)
    R = (EL + 1) * T // P
    lists = (
        blk_tab.reshape((N // 2, 4)),
        lidx.reshape((R, P)),
        lflat.reshape((R, P)),
        aff_t.reshape((EL * T, 1)),
    )
    return _moe_body(
        hidden,
        gate_up,
        down,
        gu_scale,
        d_scale,
        lists,
        N,
        tail_cnt,
        static_blocks,
        unit_scale,
        tail_unroll,
    )


def _moe_body(
    hidden,
    gate_up,
    down,
    gu_scale,
    d_scale,
    lists,
    N,
    tail_cnt,
    static_blocks,
    unit_scale=False,
    tail_unroll=1,
):
    T, H = hidden.shape
    EL, I, _ = down.shape  # noqa: E741
    assert N % 2 == 0 and static_blocks % 2 == 0
    assert H % FMAX == 0 and I % P == 0 and (H // P) % 4 == 0
    _, n_prgs, c = get_verified_program_sharding_info("moe_prefill_w8m", (0, 1), 2)
    assert n_prgs == 2, "moe_prefill_w8m runs on both cores of an LNC=2 core"
    KT, MT = H // P, I // P
    f32 = nl.float32

    # 2-D: an indirect DMA into a 3-D [2, T, H] tensor steps rows by the leading-dim stride
    out = nl.ndarray((2 * T, H), dtype=hidden.dtype, buffer=nl.shared_hbm)
    z = nl.ndarray((P, H), dtype=hidden.dtype, buffer=nl.sbuf)
    nisa.memset(dst=z, value=0.0)
    for t in range(T // P):
        nisa.dma_copy(dst=out[c * T + t * P : c * T + (t + 1) * P, :], src=z)
    # the zero fill must land before the first indirect read-modify-write of out
    nisa.core_barrier(out, (0, 1))

    def _bufs():
        return {
            "g": nl.ndarray((P, KT, 2 * I), dtype=gate_up.dtype, buffer=nl.sbuf),
            "d": nl.ndarray((P, MT, H), dtype=down.dtype, buffer=nl.sbuf),
            "sg": nl.ndarray((P, 2 * I), dtype=f32, buffer=nl.sbuf),
            "sd": nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf),
            "id": nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf),
            "off": nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf),
            "reg": nisa.register_alloc(),
            "reg_off": nisa.register_alloc(),
            "unit": unit_scale,
        }

    NB = 2
    bufs = [_bufs() for _ in range(NB)]
    gu4 = gate_up.reshape((EL, H, 2 * I))
    args = (
        hidden,
        gu4,
        down,
        gu_scale.reshape((EL, 2 * I)),
        d_scale.reshape((EL, H)),
        lists,
        out,
    )
    S2 = min(static_blocks, N) // 2
    for r in range(S2):
        _block(*args, bufs[r % NB], c, T, row_off=r)

    # dynamic tail: block pairs S2 .. S2 + tail_cnt[c] - 1
    cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt, src=tail_cnt[0:1, c : c + 1])
    n_tail = nisa.scalar_load(cnt)

    if tail_unroll == 1:

        def _tail(i):
            _block(*args, bufs[0], c, T, row_off=S2, reg_i=i)

    else:
        # two block pairs per iteration, alternating buffers: the second block's weights load
        # while the first computes (a 1-block body has no prefetch across iterations)
        U = tail_unroll
        assert S2 % U == 0 and N % (2 * U) == 0
        argsu = args[:5] + ((lists[0].reshape((N // (2 * U), 4 * U)),) + lists[1:], out)

        def _tail(i):
            for sub in range(U):
                _block(
                    *argsu,
                    bufs[sub % NB],
                    c,
                    T,
                    row_off=0,
                    reg_i=i,
                    tab_off=(S2 // U) * 4 * U + 4 * sub,
                )

    nl.fori_loop(0, n_tail, _tail)
    # sum the two partials in the DMA engines: core c adds rows [c * T/2, (c + 1) * T/2) of the
    # core-1 partial into the core-0 partial; the caller takes rows [0, T)
    nisa.core_barrier(out, (0, 1))
    half = T // 2
    R = min(4 * P, half)  # rows per dma_compute
    assert half % R == 0
    for t in range(half // R):
        r0 = c * half + t * R
        nisa.dma_compute(
            dst=out[r0 : r0 + R, :],
            srcs=[out[r0 : r0 + R, :], out[T + r0 : T + r0 + R, :]],
            reduce_op=nl.add,
        )
    nisa.core_barrier(out, (0, 1))
    return out


def routed_moe(
    hidden_states,
    expert_affinities,
    gate_up,
    down,
    gu_scale,
    d_scale,
    top_k,
    padding_mask=None,
    unit_scale=False,
):
    """One EP rank's routed experts over T tokens: hidden_states [T, H], expert_affinities
    [T, EL] (the local experts' routing weights, 0 = not routed), weights as in
    moe_prefill_w8m (FP8 + per-channel scales, or bf16 with unit_scale=True: scales unused); padding_mask [T] bool
    (True = real). Builds the per-expert block table on the device (blocks of 128 slots,
    worst-case count; blocks past the real ones run as no-ops of the dynamic tail) -> [T, H]."""
    import torch
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .thinker_decode_megakernel import KERNEL_SRC_TAG

    B, EL = 128, expert_affinities.shape[1]
    T, H = hidden_states.shape
    dev = hidden_states.device
    a = expert_affinities.to(torch.float32)
    if padding_mask is not None:
        a = a * padding_mask.reshape(T, 1).to(torch.float32)
    a_t = a.t().contiguous()  # [EL, T]
    cnt = (a_t != 0).to(torch.float32).sum(dim=1)  # [EL] exact in f32 (<= T)
    nb = torch.floor((cnt + (B - 1)) / B)
    tri = torch.tril(torch.ones(EL, EL, device=dev, dtype=torch.float32))
    cum = (tri @ nb.reshape(EL, 1)).reshape(EL)  # inclusive cumsum of blocks per expert
    excl = cum - nb
    # worst-case block count (each expert's last block partial), even
    N = min(-(-T * min(top_k, EL) // B) + EL, T * min(top_k, EL))
    N += (-N) % 16  # a multiple of 2 * tail_unroll (block pairs per unrolled tail row)
    b = torch.arange(N, device=dev, dtype=torch.float32)
    e_b = (
        (cum.reshape(1, EL) <= b.reshape(N, 1)).to(torch.float32).sum(dim=1)
    )  # [N] expert, EL = empty
    onehot = e_b.reshape(N, 1) == torch.arange(EL, device=dev, dtype=torch.float32).reshape(1, EL)
    j_b = b - (onehot.to(torch.float32) * excl.reshape(1, EL)).sum(dim=1)
    off = torch.where(
        e_b < EL, e_b * (T // B) + j_b, torch.full_like(e_b, EL * (T // B))
    )  # list row
    tab = torch.stack([e_b, off], dim=1).to(torch.int32)
    n_real = cum[EL - 1 : EL].to(torch.int32)
    # unrolled blocks (the next block's weights load during the current one); the rest run
    # in a dynamic loop. 1.4k tokens: 32 -> 118 ms vs 16 -> 130; 100 tokens: 16 is best
    S = min(16 if T <= 128 else 32, N)
    # tail blocks per iteration (prefetch inside an iteration only); the last iteration may
    # run up to U - 1 empty blocks per core
    U = 8 if T >= 2048 else 4
    # both cores MUST run the same number of tail iterations (else the collectives hang)
    nt = ((n_real - S + 1) // 2).clamp(min=0)
    nt = (nt + (U - 1)) // U
    tail = torch.cat([nt, nt]).reshape(1, 2).to(torch.int32)
    out = wrap_nki(moe_prefill_w8m)[get_logical_nc_config()](
        hidden=hidden_states.to(torch.bfloat16).contiguous(),
        aff_t=a_t,
        gate_up=gate_up,
        down=down,
        gu_scale=gu_scale,
        d_scale=d_scale,
        blk_tab=tab,
        tail_cnt=tail,
        static_blocks=S,
        src_tag=KERNEL_SRC_TAG,
        unit_scale=unit_scale,
        tail_unroll=U,
    )
    return out[:T].to(hidden_states.dtype)
