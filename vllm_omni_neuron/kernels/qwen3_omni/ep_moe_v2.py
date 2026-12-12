# SPDX-License-Identifier: Apache-2.0
"""EP MoE decode block, v2: compacted expert list + weight-stationary GEMV.

Why v1 (built on nkilib's selective-expert path; since removed) was slow
at T=1, measured on trn2 (one layer, 3 local experts hit): 215 us.

* Each of the top-k slots ran under its own runtime-trip-count loop. A skipped
  slot still cost ~11 us of loop/sync overhead, and active slots could not
  overlap each other.
* Under LNC2 both physical cores DMA'd the *full* expert weights (H-sharded
  compute, unsharded loads): 2x the necessary HBM traffic.
* nkilib's RMSNorm + router path alone took ~22 us.

v2 design (per logical rank, both physical cores run the same code):

1. RMSNorm + router in a [128, T, H/128] layout (h = p * KT + k), router
   logits on the tensor engine, softmax, then top-8 via ``max8`` and a
   threshold mask. That gives dense, renormalized affinities A[t, e] with no
   index gathers.
2. Compaction: the experts selected by any token *and* owned by this rank are
   compacted on-chip with ``nonzero_with_count`` into a list of n local ids.
   The compacted, partition-broadcast affinities come from two tiny matmuls.
3. One rolled ``fori_loop(0, n)``. Each iteration DMAs one expert's weights.
   Physical core c takes intermediate columns [c*I/2, (c+1)*I/2), so each core
   reads only half of every expert. The GEMVs run weight-stationary (measured
   2x faster than x-stationary at T=1), and the gate/up output [I, T] feeds the
   down projection directly as its moving operand.
4. The two cores exchange halves of their [H, T] partial sums SBUF-to-SBUF
   (``sendrecv``). Each core writes its half of H to the [T, H] output, which
   is this rank's partial; the caller all-reduces across ranks.

Optional shared expert (Qwen3-Omni talker): ``out += sigmoid(xn . w_sg) * SwiGLU_shared(xn)``.
The caller passes this rank's tensor-parallel slice of its intermediate dim, so
the shared output folds into the same per-rank partial as the routed experts
and rides the caller's single all-reduce.

Requires top_k <= 8 (``max8``), E <= 128, H a multiple of 128 and I a multiple
of n_prgs (I/n_prgs need not be a multiple of 128).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128


def _i_tiles(n: int):
    """[(offset, size)] tiles of at most 128 covering [0, n)."""
    return [(o, min(P, n - o)) for o in range(0, n, P)]


def _swiglu_partial(wg_sb, wd_sb, xn, tiles, KT: int, HT: int, T: int, act, pd, gu_scale=None):
    """pd[P, HT, T] = down(silu(gate(xn)) * up(xn)) for one SBUF-resident expert slice.

    wg_sb: [P, KT, 2, Ic] (h = p * KT + k), wd_sb: [P, MT, H] (row i = m * 128 + p).
    FP8 weights: ``gu_scale`` [P, MT, 2] fp32 per-intermediate-channel dequant scales; the
    fp8 stationary weights multiply the bf16 activations directly, and the scales are
    applied on the PSUM eviction (gate: inside the SiLU's input scale; up: in the same
    instruction that forms the SwiGLU product). The down-projection scale is per output
    channel h and applied by the caller.
    """
    f32 = nl.float32
    for m, (o, sz) in enumerate(tiles):
        gp = nl.ndarray((sz, T), dtype=f32, buffer=nl.psum)
        up = nl.ndarray((sz, T), dtype=f32, buffer=nl.psum)
        for k in range(KT):
            nisa.nc_matmul(
                dst=gp,
                stationary=wg_sb[:, k, 0, o : o + sz],
                moving=xn[:, :, k],
                accumulate=(k > 0),
            )
            nisa.nc_matmul(
                dst=up,
                stationary=wg_sb[:, k, 1, o : o + sz],
                moving=xn[:, :, k],
                accumulate=(k > 0),
            )
        sg = nl.ndarray((sz, T), dtype=f32, buffer=nl.sbuf)
        if gu_scale is None:
            nisa.activation(dst=sg, op=nl.silu, data=gp)
            nisa.tensor_tensor(dst=act[:sz, m, :], data1=sg, data2=up, op=nl.multiply)
        else:
            nisa.activation(dst=sg, op=nl.silu, data=gp, scale=gu_scale[:sz, m, 0:1])
            nisa.scalar_tensor_tensor(
                dst=act[:sz, m, :],
                data=up,
                op0=nl.multiply,
                operand0=gu_scale[:sz, m, 1:2],
                op1=nl.multiply,
                operand1=sg,
            )
    for ht in range(HT):
        for m, (o, sz) in enumerate(tiles):
            nisa.nc_matmul(
                dst=pd[:, ht, :],
                stationary=wd_sb[:sz, m, ht * P : (ht + 1) * P],
                moving=act[:sz, m, :],
                accumulate=(m > 0),
            )


def ep_moe_v2_body(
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
):
    """One MoE decode block on this rank's experts.

    Args:
        h_in: [B, S, H] or [T, H] HBM, pre-norm hidden states.
        gamma: [1, H] fp32 RMSNorm weight.
        router_w: [H, E] bf16 replicated router.
        gate_up: [E_local, H, 2, I] (gate | up); down: [E_local, I, H].
        ep_offset: [128, 1] fp32 HBM, every row = ep_rank * E_local.
        out: optional [T, H] HBM output.
        e_reg: optional pre-allocated register (the megakernel shares one across layers).
        shared_gate_up: optional [H, 2, Is_r] this rank's TP slice of the shared expert (gate | up).
        shared_down: [Is_r, H]; shared_gate_w: [H, 1] replicated sigmoid-gate weight.
        gate_up_scale / down_scale: FP8 routed experts (``gate_up`` / ``down`` in fp8 e4m3,
            |w| <= 240): fp32 per-output-channel dequant scales [E_local, 2, I] / [E_local, H].
    Returns:
        [T, H] HBM partial output (sum over this rank's selected experts).
    """
    H = h_in.shape[-1]
    T = 1
    for d in h_in.shape[:-1]:
        T *= d
    routed = router_w is not None  # False: dense SwiGLU MLP only (shared_* weights, gate optional)
    assert routed or shared_gate_up is not None
    assert H % P == 0
    _, n_prgs, c = get_verified_program_sharding_info("ep_moe_v2", (0, 1), 2)
    KT = H // P  # contraction tiles over H (h = p * KT + k)
    HT = H // P  # output tiles over H (h = ht * P + p)
    if routed:
        E = router_w.shape[1]
        EL = gate_up.shape[0]
        I = gate_up.shape[-1]  # noqa: E741
        assert 1 <= top_k <= 8, "ep_moe_v2 uses max8 for top-k selection"
        assert E <= P
        assert I % n_prgs == 0
        Ic = I // n_prgs
        tiles = _i_tiles(Ic)
        MT = len(tiles)
    bf = h_in.dtype
    f32 = nl.float32

    h2 = h_in.reshape((T, H))
    if out is None:
        out = nl.ndarray((T, H), dtype=bf, buffer=nl.shared_hbm)

    # ---------------- 1. RMSNorm ----------------
    x_sb = nl.ndarray((P, T, KT), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=h2.rearrange(("t", ("p", "k")), ("p", "t", "k"), {"p": P}))
    g_sb = nl.ndarray((P, KT), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=gamma.reshape((P, KT)))
    if routed:
        wr_sb = nl.ndarray((P, KT, E), dtype=router_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr_sb, src=router_w.reshape((P, KT, E)))
        off_sb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=off_sb, src=ep_offset[0:P, 0:1])

    xf = nl.ndarray((P, T, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xf, src=x_sb)
    xsq = nl.ndarray((P, T, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xsq, data1=xf, data2=xf, op=nl.multiply)
    ss = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=xsq, axis=2)
    ones_pp = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_pp, value=1.0)
    tot = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=ones_pp, moving=ss)  # every partition: sum over H
    rstd = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rstd, op=nl.rsqrt, data=tot, scale=1.0 / H, bias=eps)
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

    acc = nl.ndarray((P, HT, T), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)

    if routed:
        # ---------------- 2. Router: softmax, top-8, renormalize ----------------
        lg = nl.ndarray((T, E), dtype=f32, buffer=nl.psum)
        for k in range(KT):
            nisa.nc_matmul(
                dst=lg, stationary=xn[:, :, k], moving=wr_sb[:, k, :], accumulate=(k > 0)
            )
        mx = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=lg, axis=1, negate=True)  # -max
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
        ones_t1 = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_t1, value=1.0)
        cnt = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=cnt, stationary=ones_t1, moving=mask)  # tokens selecting each expert
        e_row = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=e_row, pattern=[[1, E]], offset=0)
        loc = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=loc, data=e_row, op0=nl.subtract, operand0=off_sb[0:1, 0:1])
        ge0 = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge0, data=loc, op0=nl.greater_equal, operand0=0.0)
        ltE = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ltE, data=loc, op0=nl.less, operand0=float(EL))
        sel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=cnt, op0=nl.greater, operand0=0.0)
        pres = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pres, data1=sel, data2=ge0, op=nl.multiply)
        nisa.tensor_tensor(dst=pres, data1=pres, data2=ltE, op=nl.multiply)
        nz = nl.ndarray((1, E + 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=nz, src=pres, index_offset=0, padding_val=0)
        n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=n_sb, src=nz[0:1, E : E + 1])
        n = nisa.scalar_load(n_sb)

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

        # compB[p, t, j] = A[t, gid_j] on every partition p.
        ones_1e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_1e, value=1.0)
        gidB = nl.ndarray((E, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=gidB, stationary=ones_1e, moving=gid)  # gidB[e, j] = gid_j
        e_col = nl.ndarray((E, 1), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=e_col, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        Mx = nl.ndarray((E, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=Mx, data=gidB, op0=nl.equal, operand0=e_col
        )  # Mx[e, j] = (e == gid_j)
        AT_ps = nl.ndarray((E, T), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=AT_ps, data=A)
        AT = nl.ndarray((E, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=AT, src=AT_ps)
        ones_ep = nl.ndarray((E, P), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_ep, value=1.0)
        compB = nl.ndarray((P, T, E), dtype=f32, buffer=nl.sbuf)
        for t in range(T):
            S_t = nl.ndarray((E, P), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=S_t, data=ones_ep, op0=nl.multiply, operand0=AT[:, t : t + 1])
            cb = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=cb, stationary=S_t, moving=Mx)
            nisa.tensor_copy(dst=compB[:, t, :], src=cb)

        # ---------------- 4. Expert loop over the compacted list ----------------
        wg_sb = nl.ndarray((P, KT, 2, Ic), dtype=gate_up.dtype, buffer=nl.sbuf)
        wd_sb = nl.ndarray((P, MT, H), dtype=down.dtype, buffer=nl.sbuf)
        act = nl.ndarray((P, MT, T), dtype=bf, buffer=nl.sbuf)
        KG = 4  # split the gate/up load so matmuls start before the whole expert lands

        fp8 = gate_up_scale is not None
        if fp8:
            assert down_scale is not None
            sgu_sb = nl.ndarray((P, MT, 2), dtype=f32, buffer=nl.sbuf)
            sd_sb = nl.ndarray((P, HT), dtype=f32, buffer=nl.sbuf)
            pds = nl.ndarray((P, HT), dtype=f32, buffer=nl.sbuf)
        cur_id = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        if e_reg is None:
            e_reg = nisa.register_alloc()
        GU_E, GU_H, GU_G = H * 2 * I, 2 * I, I  # gate_up strides [E_l, H, 2, I]
        DN_E, DN_I = I * H, H  # down strides [E_l, I, H]

        def _expert(i):
            # Local id of the i-th selected expert -> register -> scalar
            # indirection on the HBM weights. Register-offset access patterns run
            # on the hardware DGE; NkiScalar-indexed views fall back to software
            # descriptor generation on GpSimd (measured ~40 us per layer).
            nisa.tensor_copy(
                dst=cur_id,
                src=lid.ap(pattern=[[E, 1], [1, 1]], offset=0, scalar_offset=i, indirect_dim=1),
            )
            nisa.register_load(dst=e_reg, src=cur_id)
            for kg in range(KT // KG):
                ks = slice(kg * KG, (kg + 1) * KG)
                src = gate_up.ap(
                    pattern=[[GU_E, 1], [KT * GU_H, P], [GU_H, KG], [GU_G, 2], [1, Ic]],
                    offset=kg * KG * GU_H + c * Ic,
                    scalar_offset=e_reg,
                    indirect_dim=0,
                )
                nisa.dma_copy(dst=wg_sb[:, ks, :, :], src=src, dge_mode=nisa.dge_mode.hwdge)
            if all(sz == P for _, sz in tiles):
                src_d = down.ap(
                    pattern=[[DN_E, 1], [DN_I, P], [P * DN_I, MT], [1, H]],
                    offset=c * Ic * DN_I,
                    scalar_offset=e_reg,
                    indirect_dim=0,
                )
                nisa.dma_copy(dst=wd_sb, src=src_d, dge_mode=nisa.dge_mode.hwdge)
            else:
                for m, (o, sz) in enumerate(tiles):
                    src_d = down.ap(
                        pattern=[[DN_E, 1], [DN_I, sz], [1, H]],
                        offset=(c * Ic + o) * DN_I,
                        scalar_offset=e_reg,
                        indirect_dim=0,
                    )
                    nisa.dma_copy(dst=wd_sb[:sz, m, :], src=src_d, dge_mode=nisa.dge_mode.hwdge)

            if fp8:
                # scales: gate_up_scale[e, g, c*Ic + m*P + p] -> [p, m, g]; down_scale[e, ht*P + p] -> [p, ht]
                for m, (o, sz) in enumerate(tiles):
                    nisa.dma_copy(
                        dst=sgu_sb[:sz, m, :],
                        src=gate_up_scale.ap(
                            pattern=[[2 * I, 1], [1, sz], [I, 2]],
                            offset=c * Ic + o,
                            scalar_offset=e_reg,
                            indirect_dim=0,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                nisa.dma_copy(
                    dst=sd_sb,
                    src=down_scale.ap(
                        pattern=[[H, 1], [1, P], [P, HT]],
                        offset=0,
                        scalar_offset=e_reg,
                        indirect_dim=0,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            pd = nl.ndarray((P, HT, T), dtype=f32, buffer=nl.psum)
            _swiglu_partial(
                wg_sb, wd_sb, xn, tiles, KT, HT, T, act, pd, gu_scale=sgu_sb if fp8 else None
            )
            # [P, T, 1]: column i of every token block (the runtime offset is
            # applied to indirect_dim in units of that dim's stride, here 1).
            a_i = compB.ap(
                pattern=[[T * E, P], [E, T], [1, 1]], offset=0, scalar_offset=i, indirect_dim=2
            )
            for t in range(T):
                src_t = pd[:, :, t]
                if fp8:
                    nisa.tensor_tensor(dst=pds, data1=pd[:, :, t], data2=sd_sb, op=nl.multiply)
                    src_t = pds
                nisa.scalar_tensor_tensor(
                    dst=acc[:, :, t],
                    data=src_t,
                    op0=nl.multiply,
                    operand0=a_i[:, t, :],
                    op1=nl.add,
                    operand1=acc[:, :, t],
                )

        nl.fori_loop(0, n, _expert)

    # ---------------- 4b. Shared expert (TP slice), sigmoid-gated ----------------
    if shared_gate_up is not None:
        Is = shared_gate_up.shape[-1]
        assert Is % n_prgs == 0
        Isc = Is // n_prgs
        s_tiles = _i_tiles(Isc)
        wgs = nl.ndarray((P, KT, 2, Isc), dtype=shared_gate_up.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=wgs, src=shared_gate_up.reshape((P, KT, 2, Is))[:, :, :, c * Isc : (c + 1) * Isc]
        )
        wds = nl.ndarray((P, len(s_tiles), H), dtype=shared_down.dtype, buffer=nl.sbuf)
        for m, (o, sz) in enumerate(s_tiles):
            nisa.dma_copy(dst=wds[:sz, m, :], src=shared_down[c * Isc + o : c * Isc + o + sz, :])
        act_s = nl.ndarray((P, len(s_tiles), T), dtype=bf, buffer=nl.sbuf)
        pds = nl.ndarray((P, HT, T), dtype=f32, buffer=nl.psum)
        _swiglu_partial(wgs, wds, xn, s_tiles, KT, HT, T, act_s, pds)
        if shared_gate_w is None:
            for t in range(T):
                nisa.tensor_tensor(
                    dst=acc[:, :, t], data1=pds[:, :, t], data2=acc[:, :, t], op=nl.add
                )
    if shared_gate_up is not None and shared_gate_w is not None:
        # Gate logit broadcast to every partition: sum_k (w[:, k] broadcast over 128 cols)^T @ xn[:, :, k].
        wsg = nl.ndarray((P, KT), dtype=shared_gate_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wsg, src=shared_gate_w.reshape((P, KT)))
        wsg_f = nl.ndarray((P, KT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=wsg_f, src=wsg)
        glg = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
        for k in range(KT):
            wb = nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=wb, data=ones_pp, op0=nl.multiply, operand0=wsg_f[:, k : k + 1])
            nisa.nc_matmul(dst=glg, stationary=wb, moving=xn[:, :, k], accumulate=(k > 0))
        gB = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=gB, op=nl.sigmoid, data=glg)
        for t in range(T):
            nisa.scalar_tensor_tensor(
                dst=acc[:, :, t],
                data=pds[:, :, t],
                op0=nl.multiply,
                operand0=gB[:, t : t + 1],
                op1=nl.add,
                operand1=acc[:, :, t],
            )

    # ---------------- 5. Combine the two cores' I-halves, store ----------------
    HTc = HT // n_prgs
    mine = nl.ndarray((P, HTc, T), dtype=f32, buffer=nl.sbuf)
    if n_prgs > 1:
        other = 1 - c
        recv = nl.ndarray((P, HTc, T), dtype=f32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=acc[:, other * HTc : (other + 1) * HTc, :],
            dst=recv,
            send_to_rank=other,
            recv_from_rank=other,
            pipe_id=0,
        )
        nisa.tensor_tensor(
            dst=mine, data1=acc[:, c * HTc : (c + 1) * HTc, :], data2=recv, op=nl.add
        )
    else:
        nisa.tensor_copy(dst=mine, src=acc)
    out3 = out.reshape((T, HT, P))
    for t in range(T):
        tp = nl.ndarray((HTc, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=mine[:, :, t])
        o_sb = nl.ndarray((HTc, P), dtype=bf, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_sb, src=tp)
        nisa.dma_copy(dst=out3[t, c * HTc : (c + 1) * HTc, :], src=o_sb)
    return out


@nki.jit
def ep_moe_v2(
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
):
    """Standalone entry (one layer) for testing; the megakernel inlines the body."""
    return ep_moe_v2_body(
        h_in,
        gamma,
        router_w,
        gate_up,
        down,
        ep_offset,
        top_k,
        eps,
        shared_gate_up=shared_gate_up,
        shared_down=shared_down,
        shared_gate_w=shared_gate_w,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
    )
