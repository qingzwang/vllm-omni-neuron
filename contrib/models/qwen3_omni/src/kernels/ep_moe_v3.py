# SPDX-License-Identifier: Apache-2.0
"""EP MoE decode block, v3: activation-stationary GEMMs with column tiling (+ FP8 weights).

v2 ran the expert GEMVs weight-stationary: every 128x128 weight tile is loaded into
the PE array and the T (<= 4) token columns stream through. Measured on trn2 for a
[128, 512] weight chunk (gate/up, stationary hidden [128, T]):

    bf16 hidden + column tiling (128/T matmuls side by side)   0.078 us
    bf16 hidden, no tiling                                       0.237 us
    fp8 hidden (W8A8), no tiling                                 0.243 us
    fp8 hidden + double_row (cannot combine with tiling)         0.149 us

so v3 keeps the activations stationary ([128, T] occupies only T PE columns) and
packs up to four matmuls into the array's 32-column tiles (``tile_position``), with
the weights as the moving operand. FP8 weights (W8A16) multiply the bf16
activations directly: no activation quantization and no on-chip weight upcast; the
per-output-channel scales are applied on the PSUM eviction.

Layout: the gate/up output is [T, Ic] (tokens on partitions); SiLU(gate) * up is
transposed once per 128-row tile to [Ic, T] as the stationary operand of the down
projection, whose [T, H] output accumulates (affinity-weighted) straight into the
[T, H] result - no final transpose. Routing / compaction and the two-core split of
the intermediate dim are as in v2 (see ep_moe_v2).
"""

from __future__ import annotations

import os as _os

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from .ep_moe_v2 import P, _i_tiles

CT = 32  # column-tile width (T <= 32)
NCT = P // CT  # column tiles per PE array
FMAX = 512  # fp32 PSUM free size per bank

KG = 4  # k-tiles per gate_up DMA (fewer, larger descriptors; 8 / 16 measured no better)
NB_FP8 = 4  # fp8 weight buffers in flight (bf16: 2, SBUF-bound)

# FP8 SwiGLU tail rebalanced off DVE (default): silu on ACT, the token coefficient folded into
# the u product, the u scale applied after the transpose (per partition in [Ic, T]), and a
# 3-stage slot pipeline gate_up(u) / act(u - 1) / down(u - 2). 0 = the plain path (as bf16).
FAST = _os.environ.get("QWEN3_OMNI_MOE_FAST", "1") == "1"


def _chunks(n: int, w: int = FMAX):
    return [(o, min(w, n - o)) for o in range(0, n, w)]


def _gu_mm(wg_sb, xn, KT: int, Ic: int, T: int):
    """gate/up matmuls of one expert slice into PSUM (rows CT*ct + t). Ic is cut so the tiles fill
    all NCT column tiles of the PE array (column tiles run concurrently)."""
    f32 = nl.float32
    w_gu = min(FMAX, -(-Ic // max(1, NCT // 2)))
    gu_tiles = [(g, o, w) for g in range(2) for o, w in _chunks(Ic, w_gu)]
    n_banks = -(-len(gu_tiles) // NCT)
    ps = [nl.ndarray((P, FMAX), dtype=f32, buffer=nl.psum) for _ in range(n_banks)]
    for k in range(KT):
        for j, (g, o, w) in enumerate(gu_tiles):
            b, ct = divmod(j, NCT)
            nisa.nc_matmul(
                dst=ps[b][CT * ct : CT * ct + T, 0:w],
                stationary=xn[:, :, k],
                moving=wg_sb[:, k, g, o : o + w],
                tile_position=(0, CT * ct),
                tile_size=(P, CT),
                accumulate=(k > 0),
            )
    return ps, gu_tiles


def _swiglu_xs(
    wg_sb,
    wd_sb,
    xn,
    KT: int,
    Ic: int,
    H: int,
    T: int,
    acc,
    coef,
    gu_scale=None,
    d_scale=None,
    name: str = "x",
):
    """acc += coef * down(silu(gate(xn)) * up(xn)) for one SBUF-resident expert slice.

    wg_sb: [P, KT, 2, Ic] (h = p * KT + k); wd_sb: [P, MT, H] (row i = m * 128 + p);
    xn: [P, T, KT] bf16 normalized input. gu_scale: [T, 2, Ic] fp32 per-channel dequant rows
    broadcast over the T partitions. acc / d_scale: [P, 512] fp32 in "bank layout"
    (row 32 ct + t, column j <-> token t, h = 512 ct + j); coef: [P, 1] in the same rows.
    """
    _swiglu_finish(_gu_mm(wg_sb, xn, KT, Ic, T), wd_sb, Ic, H, T, acc, coef, gu_scale, d_scale)


def _fin_a(gu, Ic: int, T: int, gu_scale, coef_t, su):
    """FAST stage A: PSUM gate/up -> act [P, MT, T] bf16 = coef_t * silu(g * sg) * (u * su), i on the
    partitions (DVE: 2 gate evictions, 2 u products, 1 up-scale; ACT: silu; PE: MT transposes)."""
    f32, bf = nl.float32, nl.bfloat16
    ps, gu_tiles = gu
    tiles = _i_tiles(Ic)
    MT = len(tiles)
    gs = nl.ndarray((T, Ic), dtype=f32, buffer=nl.sbuf)
    for j, (g, o, w) in enumerate(gu_tiles):
        if g == 0:
            b, ct = divmod(j, NCT)
            nisa.tensor_tensor(
                dst=gs[:, o : o + w],
                data1=ps[b][CT * ct : CT * ct + T, 0:w],
                data2=gu_scale[:, 0, o : o + w],
                op=nl.multiply,
            )
    nisa.activation(dst=gs, op=nl.silu, data=gs)  # ACT (exp + reciprocal sit in different tables)
    act_t = nl.ndarray((T, Ic), dtype=bf, buffer=nl.sbuf)
    for j, (g, o, w) in enumerate(gu_tiles):
        if g == 1:  # (silu(g) * coef_t) * u_raw ; u's scale is applied after the transpose
            b, ct = divmod(j, NCT)
            nisa.scalar_tensor_tensor(
                dst=act_t[:, o : o + w],
                data=gs[:, o : o + w],
                op0=nl.multiply,
                operand0=coef_t,
                op1=nl.multiply,
                operand1=ps[b][CT * ct : CT * ct + T, 0:w],
            )
    Tp = T + (T % 2)  # 4-byte aligned bf16 transpose outputs
    tp = nl.ndarray((P, MT, Tp), dtype=bf, buffer=nl.psum)  # transpose: dst dtype == input dtype
    for m, (o, sz) in enumerate(tiles):
        nisa.nc_transpose(dst=tp[:, m, 0:T], data=act_t[:, o : o + sz])
    act = nl.ndarray((P, MT, T), dtype=bf, buffer=nl.sbuf)
    su_b = (
        su if T == 1 else su.ap(pattern=[[MT, P], [1, MT], [0, T]], offset=0)
    )  # broadcast over tokens
    nisa.tensor_tensor(dst=act, data1=tp[:, :, 0:T], data2=su_b, op=nl.multiply)
    return act


def _fin_b(act, wd_sb, Ic: int, H: int, T: int, acc, d_scale):
    """FAST stage B: down projection of act (from _fin_a) and acc += d_scale * down (bank layout)."""
    f32 = nl.float32
    tiles = _i_tiles(Ic)
    d_tiles = _chunks(H)
    R = CT * len(d_tiles)
    pd = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.psum)
    for m, (o, sz) in enumerate(tiles):
        for ct, (h0, w) in enumerate(d_tiles):
            nisa.nc_matmul(
                dst=pd[CT * ct : CT * ct + T, 0:w],
                stationary=act[:sz, m, :],
                moving=wd_sb[:sz, m, h0 : h0 + w],
                tile_position=(0, CT * ct),
                tile_size=(sz, CT),
                accumulate=(m > 0),
            )
    tmp = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tmp[0:R, :], data1=pd[0:R, :], data2=d_scale[0:R, :], op=nl.multiply)
    nisa.tensor_tensor(dst=acc[0:R, :], data1=tmp[0:R, :], data2=acc[0:R, :], op=nl.add)


def _swiglu_finish(
    gu, wd_sb, Ic: int, H: int, T: int, acc, coef, gu_scale=None, d_scale=None, coef_t=None, su=None
):
    """Second half of _swiglu_xs: PSUM gate/up (from _gu_mm) -> act -> down -> acc. Split so the
    caller can issue the next slot's gate/up matmuls first (PE executes in program order).
    coef_t [T, 1] / su [P, MT] (fp8 only) select the DVE-light path (see FAST)."""
    f32, bf = nl.float32, nl.bfloat16
    ps, gu_tiles = gu
    if coef_t is not None:
        _fin_b(_fin_a(gu, Ic, T, gu_scale, coef_t, su), wd_sb, Ic, H, T, acc, d_scale)
        return
    gsb = nl.ndarray((T, 2, Ic), dtype=f32, buffer=nl.sbuf)
    for j, (g, o, w) in enumerate(gu_tiles):
        b, ct = divmod(j, NCT)
        src = ps[b][CT * ct : CT * ct + T, 0:w]
        if gu_scale is None:
            nisa.tensor_copy(dst=gsb[:, g, o : o + w], src=src)
        else:
            nisa.tensor_tensor(
                dst=gsb[:, g, o : o + w], data1=src, data2=gu_scale[:, g, o : o + w], op=nl.multiply
            )
    sg = nl.ndarray((T, Ic), dtype=f32, buffer=nl.sbuf)
    # silu(g) = g / (1 + exp(-g)): exp shares the ACT table with the attention softmax
    den = nl.ndarray((T, Ic), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=den, op=nl.exp, data=gsb[:, 0, :], scale=-1.0)
    nisa.tensor_scalar(dst=den, data=den, op0=nl.add, operand0=1.0)
    nisa.reciprocal(dst=den, data=den)
    nisa.tensor_tensor(dst=sg, data1=gsb[:, 0, :], data2=den, op=nl.multiply)
    act_t = nl.ndarray((T, Ic), dtype=bf, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=act_t, data1=sg, data2=gsb[:, 1, :], op=nl.multiply)
    # ---- [T, Ic] -> [Ic, T] (stationary of the down projection)
    tiles = _i_tiles(Ic)
    act = nl.ndarray((P, len(tiles), T), dtype=bf, buffer=nl.sbuf)
    for m, (o, sz) in enumerate(tiles):
        tp = nl.ndarray((sz, T), dtype=bf, buffer=nl.psum)  # transpose: dst dtype == input dtype
        nisa.nc_transpose(dst=tp, data=act_t[:, o : o + sz])
        nisa.tensor_copy(dst=act[:sz, m, :], src=tp)
    # ---- down: one PSUM bank, compute tile ct = columns [512 ct, 512 ct + 512) at rows 32 ct + t
    d_tiles = _chunks(H)
    nd = len(d_tiles)
    assert H % FMAX == 0 and nd <= NCT, (
        f"ep_moe_v3: H={H} must be a multiple of {FMAX}, <= {NCT * FMAX}"
    )
    R = CT * nd
    pd = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.psum)
    for m, (o, sz) in enumerate(tiles):
        for ct, (h0, w) in enumerate(d_tiles):
            nisa.nc_matmul(
                dst=pd[CT * ct : CT * ct + T, 0:w],
                stationary=act[:sz, m, :],
                moving=wd_sb[:sz, m, h0 : h0 + w],
                tile_position=(0, CT * ct),
                tile_size=(sz, CT),
                accumulate=(m > 0),
            )
    # eviction over the whole bank (all 128 lanes; rows between tiles are don't-care):
    # 4x fewer DVE cycles than per-token [T, H] rows
    src = pd[0:R, :]
    if d_scale is not None:
        tmp = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp[0:R, :], data1=src, data2=d_scale[0:R, :], op=nl.multiply)
        src = tmp[0:R, :]
    if coef is None:
        nisa.tensor_tensor(dst=acc[0:R, :], data1=src, data2=acc[0:R, :], op=nl.add)
    else:
        nisa.scalar_tensor_tensor(
            dst=acc[0:R, :],
            data=src,
            op0=nl.multiply,
            operand0=coef[0:R, :],
            op1=nl.add,
            operand1=acc[0:R, :],
        )


def _load_h_rows(dst, t_hbm, rest, att: bool, KT: int, J: int, n_prgs: int, post=None):
    """dst [P, KT, *rest] <- t_hbm (leading dim H) in the kernel's h <-> (p, k) mapping:
    natural h = p * KT + k, or (att) the attention layout h = (k // J) * (H / n_prgs) + J * p + k % J."""
    post = post or (lambda v: v)
    if not att:
        nisa.dma_copy(dst=dst, src=post(t_hbm.reshape((P, KT) + rest)), dge_mode=nisa.dge_mode.none)
        return
    for cc in range(n_prgs):  # each H-half is a natural (p, j) split: h = cc * Hh + J * p + j
        v = t_hbm.reshape((n_prgs * P, J) + rest)[cc * P : (cc + 1) * P]
        nisa.dma_copy(dst=dst[:, cc * J : (cc + 1) * J], src=post(v), dge_mode=nisa.dge_mode.none)


def ep_moe_v3_preload(gamma, router_w, H: int, n_prgs: int):
    """Static per-layer MoE inputs (attention layout) as SBUF tensors, for issuing ahead of the
    layer (``pre_moe`` of ep_moe_v3_body)."""
    KT = H // P
    J = KT // n_prgs
    g = nl.ndarray((P, KT), dtype=nl.float32, buffer=nl.sbuf)
    _load_h_rows(g, gamma, (), True, KT, J, n_prgs)
    out = {"g": g}
    if router_w is not None:
        E = router_w.shape[1]
        wr = nl.ndarray((P, KT, E), dtype=router_w.dtype, buffer=nl.sbuf)
        _load_h_rows(wr, router_w, (E,), True, KT, J, n_prgs)
        out["wr"] = wr
    return out


def ep_moe_v3_buffers(H: int, Ic: int, T: int, w_dtype, fp8: bool, e_reg=None, zero: bool = True):
    """Weight / scale buffers of the routed-expert loop. Allocate once per kernel and pass to every
    layer's ``ep_moe_v3_body(moe_bufs=...)``: one zeroing per kernel instead of per layer (slots
    past n compute on whatever a buffer holds, which must be finite)."""
    KT, MT = H // P, len(_i_tiles(Ic))
    NB = NB_FP8 if fp8 else 2  # SBUF: NB * (2 * H * Ic + MT * H) * dtype bytes per partition
    bufs = []
    for u in range(NB):
        b = {
            "g": nl.ndarray((P, KT, 2, Ic), dtype=w_dtype, buffer=nl.sbuf),
            "d": nl.ndarray((P, MT, H), dtype=w_dtype, buffer=nl.sbuf),
            "id": nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf),
            "reg": (e_reg if (u == 0 and e_reg is not None) else nisa.register_alloc()),
        }
        if fp8:
            b["sg"] = nl.ndarray((T, 2, Ic), dtype=nl.float32, buffer=nl.sbuf)
            b["sd"] = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.sbuf)  # bank layout
            b["su"] = nl.ndarray(
                (P, MT), dtype=nl.float32, buffer=nl.sbuf
            )  # up scale, i = m * 128 + p
        if zero:
            for k, v in b.items():
                if k not in ("id", "reg"):
                    nisa.memset(dst=v, value=0.0)
        bufs.append(b)
    return bufs


def ep_moe_v3_body(
    h_in,
    gamma,
    router_w,
    gate_up,
    down,
    ep_offset,
    top_k: int,
    eps: float,
    out=None,
    e_reg=None,
    shared_gate_up=None,
    shared_down=None,
    shared_gate_w=None,
    gate_up_scale=None,
    down_scale=None,
    static_slots=None,
    zero_bufs=True,
    moe_bufs=None,
    x_sb_in=None,
    out_att=False,
    pre_moe=None,
    consts=None,
):
    """Same contract as ``ep_moe_v2_body`` (incl. FP8 ``gate_up_scale`` [E_local, 2, I] /
    ``down_scale`` [E_local, H]); requires T = B * S <= 32.

    SBUF hand-off (decode megakernel): ``x_sb_in`` is the full input already in SBUF in the
    attention_block_tkg layout [P, T, KT] with h = (k // J) * (H / n_prgs) + J * p + k % J,
    J = KT / n_prgs (``h_in`` is then ignored). Every H-indexed weight (gamma, router, expert
    and shared gate/up) is loaded with the same mapping, so the contraction is unchanged.
    ``out_att`` returns this core's half of the output in SBUF as [P, J, T] bf16 with
    h = c * H / n_prgs + J * p + j (attention_block_tkg's transposed SBUF output layout)
    instead of storing [T, H] to HBM.

    ``pre_moe``: gamma / router already in SBUF (ep_moe_v3_preload, attention layout only).
    ``consts``: a dict shared across layers; layer-invariant constants (selectors, iotas,
    ep_offset) are built on first use and reused.
    """
    att = x_sb_in is not None
    if att:
        _, T, KT_in = x_sb_in.shape
        H = P * KT_in
    else:
        H = h_in.shape[-1]
        T = 1
        for d in h_in.shape[:-1]:
            T *= d
    assert T <= CT, f"ep_moe_v3: T={T} > {CT}"
    routed = router_w is not None
    assert routed or shared_gate_up is not None
    assert H % P == 0 and H % 2 == 0
    _, n_prgs, c = get_verified_program_sharding_info("ep_moe_v3", (0, 1), 2)
    KT = H // P
    J = KT // n_prgs  # k per H-half in the attention layout
    Hh = H // n_prgs
    bf = x_sb_in.dtype if att else h_in.dtype
    f32 = nl.float32

    def _load_h(dst, t_hbm, rest, post=None):
        _load_h_rows(dst, t_hbm, rest, att, KT, J, n_prgs, post)

    assert pre_moe is None or att, "pre_moe needs the attention layout"
    K = consts if consts is not None else {}

    def _const(name, build):
        if name not in K:
            K[name] = build()
        return K[name]

    def _filled(shape, value, dtype=f32):
        t = nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)
        nisa.memset(dst=t, value=value)
        return t

    def _iota(shape, pattern, cm=0):
        t = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=t, pattern=pattern, offset=0, **({"channel_multiplier": cm} if cm else {}))
        return t

    if not att:
        h2 = h_in.reshape((T, H))
        if out is None:
            out = nl.ndarray((T, H), dtype=bf, buffer=nl.shared_hbm)

    # ---------------- 1. RMSNorm (as v2) ----------------
    if att:
        x_sb = x_sb_in
    else:
        x_sb = nl.ndarray((P, T, KT), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x_sb,
            src=h2.rearrange(("t", ("p", "k")), ("p", "t", "k"), {"p": P}),
            dge_mode=nisa.dge_mode.none,
        )
    if pre_moe is not None:
        g_sb = pre_moe["g"]
    else:
        g_sb = nl.ndarray((P, KT), dtype=f32, buffer=nl.sbuf)
        _load_h(g_sb, gamma, ())
    xf = nl.ndarray((P, T, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xf, src=x_sb)
    xsq = nl.ndarray((P, T, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xsq, data1=xf, data2=xf, op=nl.multiply)
    ss = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=xsq, axis=2)
    ones_pp = _const("ones_pp", lambda: _filled((P, P), 1.0))
    tot = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=ones_pp, moving=ss)
    rstd = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    # rsqrt(mean + eps) on GpSimd (its ALU has rsqrt): no ACT table switch (~1.3 us each)
    ms = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=ms, data=tot, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=eps
    )
    nisa.tensor_scalar(dst=rstd, data=ms, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((P, T, KT), dtype=bf, buffer=nl.sbuf)
    for t in range(T):
        nisa.scalar_tensor_tensor(
            dst=xn[:, t, :],
            data=xf[:, t, :],
            op0=nl.multiply,
            operand0=rstd[:, t : t + 1],
            op1=nl.multiply,
            operand1=g_sb,
        )

    # accumulator in bank layout (see _swiglu_xs); Rsel[t, p] = (p % 32 == t) broadcasts a
    # per-token [T, X] tensor to the bank rows: matmul(stationary=Rsel, moving=X) -> [P, X]
    acc = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    nd = H // FMAX

    def _rsel():
        rs_f = _iota((T, P), [[0, NCT], [1, CT]], cm=-1)
        r = nl.ndarray((T, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r, data=rs_f, op0=nl.equal, operand0=0.0)
        return r

    Rsel = _const("Rsel", _rsel)

    if routed:
        E = router_w.shape[1]
        EL = gate_up.shape[0]
        # gate_up: [EL, H, 2, I], or core-split [EL, n_prgs, H, 2, I / n_prgs] (each core's
        # slice contiguous: long DMA runs, which matters most for 1-byte FP8 weights)
        split = len(gate_up.shape) == 5
        I = gate_up.shape[-1] * (gate_up.shape[1] if split else 1)  # noqa: E741
        assert not split or gate_up.shape[1] == n_prgs, f"core-split gate_up needs {n_prgs} slices"
        assert 1 <= top_k <= 8 and E <= P and I % n_prgs == 0
        Ic = I // n_prgs
        tiles = _i_tiles(Ic)
        MT = len(tiles)
        if pre_moe is not None:
            wr_sb = pre_moe["wr"]
        else:
            wr_sb = nl.ndarray((P, KT, E), dtype=router_w.dtype, buffer=nl.sbuf)
            _load_h(wr_sb, router_w, (E,))

        def _off():
            o = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=o, src=ep_offset[0:P, 0:1], dge_mode=nisa.dge_mode.none)
            return o

        off_sb = _const("off", _off)

        # ---------------- 2. Router (as v2) ----------------
        lg = nl.ndarray((T, E), dtype=f32, buffer=nl.psum)
        for k in range(KT):
            nisa.nc_matmul(
                dst=lg, stationary=xn[:, :, k], moving=wr_sb[:, k, :], accumulate=(k > 0)
            )
        mx = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=lg, axis=1, negate=True)
        ex = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=ex, op=nl.exp, data=lg, bias=mx)
        t8 = nl.ndarray((T, 8), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=t8, src=ex)
        s8 = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s8, op=nl.add, data=t8[:, 0:top_k], axis=1)
        inv = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=s8)
        mask = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=mask, data=ex, op0=nl.greater_equal, operand0=t8[:, top_k - 1 : top_k]
        )
        A = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=A, data=ex, op0=nl.multiply, operand0=inv, op1=nl.multiply, operand1=mask
        )

        # ---------------- 3. Compact this rank's selected experts ----------------
        ones_t1 = _const("ones_t1", lambda: _filled((T, 1), 1.0))
        cnt = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=cnt, stationary=ones_t1, moving=mask)

        def _local_mask():  # 1 for this rank's experts: 0 <= e - offset < EL
            e_row = _iota((1, E), [[1, E]])
            loc = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=loc, data=e_row, op0=nl.subtract, operand0=off_sb[0:1, 0:1])
            ge0 = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ge0, data=loc, op0=nl.greater_equal, operand0=0.0)
            ltE = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ltE, data=loc, op0=nl.less, operand0=float(EL))
            m = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=m, data1=ge0, data2=ltE, op=nl.multiply)
            return m

        local_m = _const("local_m", _local_mask)
        sel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=cnt, op0=nl.greater, operand0=0.0)
        pres = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pres, data1=sel, data2=local_m, op=nl.multiply)
        nz = nl.ndarray((1, E + 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=nz, src=pres, index_offset=0, padding_val=0)
        n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_sb, src=nz[0:1, E : E + 1])
        gid = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gid, src=nz[0:1, 0:E])
        lid_f = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=lid_f,
            data=gid,
            op0=nl.subtract,
            operand0=off_sb[0:1, 0:1],
            op1=nl.maximum,
            operand1=0.0,
        )
        lid = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lid, src=lid_f)
        # compT[t, j] = A[t, gid_j]  (tokens on partitions)
        ones_1e = _const("ones_1e", lambda: _filled((1, E), 1.0))
        gidB = nl.ndarray((E, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=gidB, stationary=ones_1e, moving=gid)
        e_col = _const("e_col", lambda: _iota((E, 1), [[0, 1]], cm=1))
        Mx = nl.ndarray((E, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=Mx, data=gidB, op0=nl.equal, operand0=e_col)
        AT_ps = nl.ndarray((E, T), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=AT_ps, data=A)
        AT = nl.ndarray((E, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=AT, src=AT_ps)
        cT_ps = nl.ndarray((T, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=cT_ps, stationary=AT, moving=Mx)
        compT = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=compT, src=cT_ps)

        # ---------------- 4. Expert loop: S static slots over NB rotating buffers ----------------
        # Every fori_loop boundary is a cross-engine barrier (~15-20 us measured on trn2), so the
        # common case has no dynamic loop: S slots are unrolled, slot u loads into buffer u % NB
        # (load u + NB waits only for compute u, so up to NB loads are in flight). Slots past n
        # carry the out-of-range id EL - the load is skipped (oob_mode.skip) and the compute
        # runs on the stale (finite: zeroed at start) buffer with affinity 0. Slots S..n-1
        # (rare) run in a serial dynamic tail loop.
        fp8 = gate_up_scale is not None
        assert not fp8 or down_scale is not None
        NB = NB_FP8 if fp8 else 2  # SBUF: NB * (2 * H * Ic + MT * H) * dtype bytes per partition
        MT = len(_i_tiles(Ic))
        fast = FAST and fp8 and Ic % P == 0
        S = (
            static_slots
            if static_slots is not None
            else int(
                _os.environ.get(f"QWEN3_OMNI_MOE_SLOTS_T{T}", {1: 3, 8: 24, 16: 32}.get(T, 12))
            )
        )
        S = max(1, min(S, E))
        assert not att or J % KG == 0, f"attention layout needs KG={KG} | J={J}"
        W = E + 1
        GU_E = H * 2 * I
        DN_E, DN_I = I * H, H
        ENG = (nisa.engine.sync, nisa.engine.scalar)  # alternate the two HWDGE queues
        oob = nisa.oob_mode.skip

        if moe_bufs is not None:
            bufs = moe_bufs
            assert len(bufs) == NB and tuple(bufs[0]["g"].shape) == (P, KT, 2, Ic), (
                "moe_bufs shape mismatch"
            )
        else:
            bufs = ep_moe_v3_buffers(H, Ic, T, gate_up.dtype, fp8, e_reg=e_reg, zero=zero_bufs)

        # slot ids (EL padding) and affinities masked to 0 past n
        n_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_f, src=n_sb)
        j_row = _const("j_row", lambda: _iota((1, W), [[1, W]]))
        valid = nl.ndarray((1, W), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=j_row, op0=nl.less, operand0=n_f[0:1, 0:1])
        lp = nl.ndarray((1, W), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=lp, value=0.0)
        nisa.tensor_copy(dst=lp[0:1, 0:E], src=lid_f)
        nisa.tensor_scalar(dst=lp, data=lp, op0=nl.subtract, operand0=float(EL))
        nisa.tensor_tensor(dst=lp, data1=lp, data2=valid, op=nl.multiply)
        nisa.tensor_scalar(dst=lp, data=lp, op0=nl.add, operand0=float(EL))
        lid_all = nl.ndarray((1, W), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lid_all, src=lp)
        ones_1t = _const("ones_1t", lambda: _filled((1, T), 1.0))
        vT = nl.ndarray((T, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=vT, stationary=ones_1t, moving=valid[0:1, 0:E]
        )  # valid broadcast to T rows
        compM = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=compM, data1=compT, data2=vT, op=nl.multiply)
        cmb_ps = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=cmb_ps, stationary=Rsel, moving=compM)
        cmb = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)  # [bank row, slot] affinity
        nisa.tensor_copy(dst=cmb, src=cmb_ps)

        def _load(bf_, id_src, q):
            nisa.tensor_copy(dst=bf_["id"], src=id_src)
            nisa.register_load(dst=bf_["reg"], src=bf_["id"])
            reg = bf_["reg"]
            for kg in range(KT // KG):
                ks = slice(kg * KG, (kg + 1) * KG)
                k0 = kg * KG
                # first H row of this k-group and the row stride between partitions
                row0, pstr = ((k0 // J) * Hh + k0 % J, J) if att else (k0, KT)
                if split:
                    # one contiguous KG * 2 * Ic run per partition: few, large descriptors
                    src = gate_up.ap(
                        pattern=[[GU_E, 1], [pstr * 2 * Ic, P], [1, KG * 2 * Ic]],
                        offset=c * H * 2 * Ic + row0 * 2 * Ic,
                        scalar_offset=reg,
                        indirect_dim=0,
                    )
                    dst = bf_["g"].reshape((P, KT * 2 * Ic))[
                        :, kg * KG * 2 * Ic : (kg + 1) * KG * 2 * Ic
                    ]
                else:
                    src = gate_up.ap(
                        pattern=[[GU_E, 1], [pstr * 2 * I, P], [2 * I, KG], [I, 2], [1, Ic]],
                        offset=row0 * 2 * I + c * Ic,
                        scalar_offset=reg,
                        indirect_dim=0,
                    )
                    dst = bf_["g"][:, ks, :, :]
                nisa.dma_copy(
                    dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=ENG[q % 2], oob_mode=oob
                )
                q += 1
            if all(sz == P for _, sz in tiles):
                src_d = down.ap(
                    pattern=[[DN_E, 1], [DN_I, P], [P * DN_I, MT], [1, H]],
                    offset=c * Ic * DN_I,
                    scalar_offset=reg,
                    indirect_dim=0,
                )
                nisa.dma_copy(
                    dst=bf_["d"],
                    src=src_d,
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=ENG[q % 2],
                    oob_mode=oob,
                )
                q += 1
            else:
                for m, (o, sz) in enumerate(tiles):
                    src_d = down.ap(
                        pattern=[[DN_E, 1], [DN_I, sz], [1, H]],
                        offset=(c * Ic + o) * DN_I,
                        scalar_offset=reg,
                        indirect_dim=0,
                    )
                    nisa.dma_copy(
                        dst=bf_["d"][:sz, m, :],
                        src=src_d,
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=ENG[q % 2],
                        oob_mode=oob,
                    )
                    q += 1
            if fp8:
                # per-channel scale rows broadcast to the T token partitions (stride-0 partition dim)
                nisa.dma_copy(
                    dst=bf_["sg"],
                    src=gate_up_scale.ap(
                        pattern=[[2 * I, 1], [0, T], [I, 2], [1, Ic]],
                        offset=c * Ic,
                        scalar_offset=reg,
                        indirect_dim=0,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=ENG[q % 2],
                    oob_mode=oob,
                )
                if fast:  # up scale with channel i = m * 128 + p on the partitions
                    nisa.dma_copy(
                        dst=bf_["su"],
                        src=gate_up_scale.ap(
                            pattern=[[2 * I, 1], [1, P], [P, MT]],
                            offset=I + c * Ic,
                            scalar_offset=reg,
                            indirect_dim=0,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=ENG[0],
                        oob_mode=oob,
                    )
                for ct in range(nd):  # bank rows 32 ct .. 32 ct + T <- scale[512 ct : 512 ct + 512]
                    nisa.dma_copy(
                        dst=bf_["sd"][CT * ct : CT * ct + T, :],
                        src=down_scale.ap(
                            pattern=[[H, 1], [0, T], [1, FMAX]],
                            offset=ct * FMAX,
                            scalar_offset=reg,
                            indirect_dim=0,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=ENG[(q + 1 + ct) % 2],
                        oob_mode=oob,
                    )
                q += 1 + nd
            return q

        def _finish(gu, bf_, a_col, t_col=None):
            _swiglu_finish(
                gu,
                bf_["d"],
                Ic,
                H,
                T,
                acc,
                a_col,
                gu_scale=bf_["sg"] if fp8 else None,
                d_scale=bf_["sd"] if fp8 else None,
                coef_t=t_col,
                su=bf_.get("su") if t_col is not None else None,
            )

        def _compute(bf_, a_col):
            _finish(_gu_mm(bf_["g"], xn, KT, Ic, T), bf_, a_col)

        # software pipeline in program order (the PE executes in order): gate/up of slot u is
        # issued before the DVE/ACT-latency-bound tail of slot u - 1
        q = 0
        if fast:
            # 3 stages in program order: gate/up(u), act(u - 1), down(u - 2) -> no PE stall on the
            # DVE/ACT chain nor on the act eviction
            pa, pb = None, None
            for u in range(S + 2):
                if u < S:
                    q = _load(bufs[u % NB], lid_all[0:1, u : u + 1], q)
                    gu_u = (
                        _gu_mm(bufs[u % NB]["g"], xn, KT, Ic, T),
                        bufs[u % NB],
                        compM[:, u : u + 1],
                    )
                nb = None
                if pa is not None:
                    gu_p, bf_p, t_p = pa
                    nb = (_fin_a(gu_p, Ic, T, bf_p["sg"], t_p, bf_p["su"]), bf_p)
                if pb is not None:
                    _fin_b(pb[0], pb[1]["d"], Ic, H, T, acc, pb[1]["sd"])
                pb, pa = nb, (gu_u if u < S else None)
        else:
            pend = None
            for u in range(S):
                q = _load(bufs[u % NB], lid_all[0:1, u : u + 1], q)
                gu_u = _gu_mm(bufs[u % NB]["g"], xn, KT, Ic, T)
                if pend is not None:
                    _finish(*pend)
                pend = (gu_u, bufs[u % NB], cmb[:, u : u + 1])
            _finish(*pend)

        # slots S..n-1 (rare) in a serial dynamic loop after the static slots. Every loop boundary
        # drains all engines (~16 us), so it is only emitted when a rank can get more than S experts.
        if S < min(E, top_k * T):
            nt_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=nt_f, data=n_f, op0=nl.subtract, operand0=float(S), op1=nl.maximum, operand1=0.0
            )
            nt_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=nt_i, src=nt_f)
            n_tail = nisa.scalar_load(nt_i)

            def _tail(i):
                _load(
                    bufs[0],
                    lid_all.ap(pattern=[[W, 1], [1, 1]], offset=S, scalar_offset=i, indirect_dim=1),
                    0,
                )
                if fast:
                    # same arithmetic as the static FAST slots: an expert must give bit-identical
                    # results whether it lands in a static slot or in the tail, otherwise outputs
                    # depend on the batch (T=1 has 3 static slots, T=4 has 12)
                    t_col = compM.ap(
                        pattern=[[E, T], [1, 1]], offset=S, scalar_offset=i, indirect_dim=1
                    )
                    _fin_b(
                        _fin_a(
                            _gu_mm(bufs[0]["g"], xn, KT, Ic, T),
                            Ic,
                            T,
                            bufs[0]["sg"],
                            t_col,
                            bufs[0]["su"],
                        ),
                        bufs[0]["d"],
                        Ic,
                        H,
                        T,
                        acc,
                        bufs[0]["sd"],
                    )
                else:
                    _compute(
                        bufs[0],
                        cmb.ap(pattern=[[E, P], [1, 1]], offset=S, scalar_offset=i, indirect_dim=1),
                    )

            nl.fori_loop(0, n_tail, _tail)

    # ---------------- 4b. Shared expert (TP slice), optionally sigmoid-gated ----------------
    if shared_gate_up is not None:
        Is = shared_gate_up.shape[-1]
        assert Is % n_prgs == 0
        Isc = Is // n_prgs
        s_tiles = _i_tiles(Isc)
        wgs = nl.ndarray((P, KT, 2, Isc), dtype=shared_gate_up.dtype, buffer=nl.sbuf)
        _load_h(wgs, shared_gate_up, (2, Is), post=lambda v: v[:, :, :, c * Isc : (c + 1) * Isc])
        wds = nl.ndarray((P, len(s_tiles), H), dtype=shared_down.dtype, buffer=nl.sbuf)
        for m, (o, sz) in enumerate(s_tiles):
            nisa.dma_copy(
                dst=wds[:sz, m, :],
                src=shared_down[c * Isc + o : c * Isc + o + sz, :],
                dge_mode=nisa.dge_mode.none,
            )
        coef = None
        if shared_gate_w is not None:
            wsg = nl.ndarray((P, KT, 1), dtype=shared_gate_w.dtype, buffer=nl.sbuf)
            _load_h(wsg, shared_gate_w, (1,))
            glg = nl.ndarray((T, 1), dtype=f32, buffer=nl.psum)
            for k in range(KT):
                nisa.nc_matmul(
                    dst=glg, stationary=xn[:, :, k], moving=wsg[:, k, :], accumulate=(k > 0)
                )
            coef_t = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=coef_t, op=nl.sigmoid, data=glg)
            cb_ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=cb_ps, stationary=Rsel, moving=coef_t)
            coef = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=coef, src=cb_ps)
        _swiglu_xs(wgs, wds, xn, KT, Isc, H, T, acc, coef)

    # ---------------- 5. Combine the two cores' I-halves, store ----------------
    # core c owns compute tiles [c * ndc, (c + 1) * ndc) = bank rows [c * ndc * 32, ...)
    assert nd % n_prgs == 0
    ndc = nd // n_prgs
    r0, r1 = c * ndc * CT, (c + 1) * ndc * CT
    mine = nl.ndarray((P, FMAX), dtype=bf, buffer=nl.sbuf)
    if n_prgs > 1:
        other = 1 - c
        recv = nl.ndarray((P, FMAX), dtype=f32, buffer=nl.sbuf)
        # only the T live rows of each tile (rows 32 ct + t): sending the whole 64-row band moved
        # 128 KB/core and took ~8 us at T=1
        for s_ in range(ndc):
            ro, rm = (other * ndc + s_) * CT, (c * ndc + s_) * CT
            nisa.sendrecv(
                src=acc[ro : ro + T, :],
                dst=recv[rm : rm + T, :],
                send_to_rank=other,
                recv_from_rank=other,
                pipe_id=0,
            )
        for s_ in range(ndc):
            rm = (c * ndc + s_) * CT
            nisa.tensor_tensor(
                dst=mine[rm : rm + T, :],
                data1=acc[rm : rm + T, :],
                data2=recv[rm : rm + T, :],
                op=nl.add,
            )
    else:
        nisa.tensor_copy(dst=mine[r0:r1, :], src=acc[r0:r1, :])
    if out_att:
        # bank rows -> [P, J, T]: o[p, j, t] = mine[32 ct + t, h - 512 ct], h = c * Hh + J * p + j.
        # Own tile s (ct = c * ndc + s) holds partitions p in [s * PS, (s + 1) * PS), PS = 512 / J,
        # at column J * (p - s * PS) + j. One selector matmul per (s, j): stationary
        # mine[32 ct : 32 ct + T, j::J] ([T, PS]) times the [T, T] identity -> PSUM rows p.
        PS = FMAX // J
        assert ndc * PS == P, f"out_att needs H / n_prgs = {ndc * FMAX} == {J} * {P}"

        def _idm():
            rT = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=rT, data=Rsel)  # [P, T]: (p % 32 == t)
            t = nl.ndarray((P, T), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=t, src=rT)
            return t

        idm = _const("idm", _idm)
        po = nl.ndarray((P, J, T), dtype=f32, buffer=nl.psum)
        for s in range(ndc):
            r = (c * ndc + s) * CT
            for j in range(J):
                nisa.nc_matmul(
                    dst=po[s * PS : (s + 1) * PS, j, :],
                    stationary=mine[r : r + T, :].ap(pattern=[[FMAX, T], [J, PS]], offset=j),
                    moving=idm[r : r + T, :],
                    tile_position=(r, s * PS),
                    tile_size=(CT, PS),
                )
        o_att = nl.ndarray((P, J, T), dtype=bf, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_att, src=po)
        return o_att
    for ct in range(c * ndc, (c + 1) * ndc):
        nisa.dma_copy(
            dst=out[:, ct * FMAX : (ct + 1) * FMAX],
            src=mine[ct * CT : ct * CT + T, :],
            dge_mode=nisa.dge_mode.none,
        )
    return out


@nki.jit
def ep_moe_v3(
    h_in,
    gamma,
    router_w,
    gate_up,
    down,
    ep_offset,
    shared_gate_up=None,
    shared_down=None,
    shared_gate_w=None,
    gate_up_scale=None,
    down_scale=None,
    top_k: int = 8,
    eps: float = 1e-6,
    static_slots: int = -1,
    zero_bufs: bool = True,
    sbuf_io: bool = False,
):
    """Standalone entry (one layer) for testing; the megakernel inlines the body.

    ``sbuf_io`` exercises the megakernel's SBUF hand-off (attention-layout input / output)."""
    kw = dict(
        shared_gate_up=shared_gate_up,
        shared_down=shared_down,
        shared_gate_w=shared_gate_w,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
        static_slots=(None if static_slots < 0 else static_slots),
        zero_bufs=zero_bufs,
    )
    if not sbuf_io:
        return ep_moe_v3_body(h_in, gamma, router_w, gate_up, down, ep_offset, top_k, eps, **kw)
    H = h_in.shape[-1]
    T = 1
    for d in h_in.shape[:-1]:
        T *= d
    _, n_prgs, c = get_verified_program_sharding_info("ep_moe_v3", (0, 1), 2)
    KT, J, Hh = H // P, H // P // n_prgs, H // n_prgs
    x_att = nl.ndarray((P, T, KT), dtype=h_in.dtype, buffer=nl.sbuf)
    for cc in range(n_prgs):
        nisa.dma_copy(
            dst=x_att[:, :, cc * J : (cc + 1) * J],
            src=h_in.ap(pattern=[[J, P], [H, T], [1, J]], offset=cc * Hh),
        )
    o = ep_moe_v3_body(
        None,
        gamma,
        router_w,
        gate_up,
        down,
        ep_offset,
        top_k,
        eps,
        x_sb_in=x_att,
        out_att=True,
        **kw,
    )
    out = nl.ndarray((T, H), dtype=h_in.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out.ap(pattern=[[J, P], [1, J], [H, T]], offset=c * Hh), src=o)
    return out
