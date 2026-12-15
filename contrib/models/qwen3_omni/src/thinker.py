# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni-30B-A3B thinker text decoder on Neuron (per-layer path).

Architecture: 48 x [RMSNorm -> GQA attention (32q/4kv, QK-norm, interleaved
M-RoPE) -> residual -> Qwen3-MoE (128 experts, top-8, softmax + renorm,
SwiGLU, I=768) -> residual] -> RMSNorm -> LM head.

Parallelism on one trn2 chip (4 logical cores, LNC=2):
  * attention: TP4 (8 q heads + 1 kv head per rank), SP layout in prefill
  * MoE: EP4 (32 local experts per rank, full I=768), router replicated
  * LM head: vocab-sharded column-parallel + on-device sampling

Prefill runs layer by layer. Decode runs all 48 layers in one fused NKI
megakernel (``kernels/qwen3_omni/thinker_decode_megakernel.py``) with in-kernel
TP/EP all-reduces; ``QWEN3_OMNI_DECODE_MEGAKERNEL=0`` selects the per-layer
decode path instead.
"""

from __future__ import annotations

import logging
import os

import nki.language as nl
import torch
import torch.nn as nn
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    RouterActFnType,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm_neuron import functional as NF
from vllm_neuron.functional.moe.moe_cte import MoECTEImplementation
from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsEncoderWarmup,
    SupportsMRoPE,
)
from vllm_neuron.model.qwen3_vl.model_bf16 import (
    Qwen3VLTextAttention,
    Qwen3VLTextRMSNorm,
)
from vllm_neuron.model.qwen3_vl.model_common import (
    Qwen3VLGenerationMixin,
    Qwen3VLTextBackboneForwardMixin,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerDummyInputsBuilder,
    Qwen3OmniMoeThinkerMultiModalProcessor,
    Qwen3OmniMoeThinkerProcessingInfo,
)

from .config import Qwen3OmniThinkerConfig, Qwen3OmniThinkerTextConfig

logger = logging.getLogger(__name__)

# Decode megakernel configuration (defaults = the measured best, see the package README):
#   QWEN3_OMNI_FP8=1            FP8 e4m3 routed experts, per-channel scales (W8A16), prefill + decode
#   QWEN3_OMNI_MK_MOE=3         MoE v3 (activation-stationary, column-tiled); 2 = v2
#   QWEN3_OMNI_MK_SBUF=1        SBUF-resident residual stream (v3 only), all-gather reductions
#   QWEN3_OMNI_MK_PREFETCH=1    prefetch the next layer's attention weights (SBUF flow)
# Prefill MoE (FP8): QWEN3_OMNI_MOE_CTE_IMPL=w8m (default; kernels/moe_prefill.py, slot mapping
# built in-kernel) | w8 (same kernel, nkilib build_blockwise_mapping) | shard_on_i_hybrid |
# shard_on_i (nkilib). QWEN3_OMNI_MOE_W8_STATIC: unrolled blocks (default 16 at T <= 128, else 32).
_MK_MOE = int(os.environ.get("QWEN3_OMNI_MK_MOE", "3"))
_MK_SBUF = int(os.environ.get("QWEN3_OMNI_MK_SBUF", "1" if _MK_MOE == 3 else "0"))
_MK_PREFETCH = int(os.environ.get("QWEN3_OMNI_MK_PREFETCH", "1"))

HF_THINKER_PREFIX = "thinker.model"


# ---------------------------------------------------------------------------
# Expert-parallel topology helpers
# ---------------------------------------------------------------------------


def _moe_parallel_layout():
    """Return (ep_degree, ep_rank, ep_tp_group, tp_degree, moe_group)."""
    from vllm.config import get_current_vllm_config

    tp_group = get_tp_group()
    vllm_config = get_current_vllm_config()
    if vllm_config.parallel_config.enable_expert_parallel:
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_ep_degree,
            get_neuron_ep_rank,
            get_neuron_ep_tp_group,
        )

        ep_degree = get_neuron_ep_degree()
        ep_rank = get_neuron_ep_rank()
        ep_tp_group = get_neuron_ep_tp_group() if ep_degree > 1 else tp_group
        tp_degree = ep_tp_group.world_size if ep_degree > 1 else tp_group.world_size
    else:
        ep_degree, ep_rank = 1, 0
        ep_tp_group = tp_group
        tp_degree = tp_group.world_size
    return ep_degree, ep_rank, ep_tp_group, tp_degree, tp_group


def expert_gate_up_loader(
    total_experts: int,
    local_lo: int,
    num_local: int,
    i_per_rank: int,
    tp_degree: int,
) -> SafetensorsWeightLoader:
    """HF ``[gate_0..gate_{E-1}, up_0..up_{E-1}]`` ([I, H] each) ->
    ``[E_local, H, 2 * I_r]`` laid out as ``[E_local, H, 2, I_r]`` (gate | up).

    ``rank`` is the TP rank. Under pure EP (tp_degree == 1) the intermediate is
    unsharded; otherwise the EP-TP sub-rank picks the I-shard.
    """

    def transform(slices, rank):
        tp_sub = rank % tp_degree
        i0, i1 = tp_sub * i_per_rank, (tp_sub + 1) * i_per_rank
        out = []
        for e in range(local_lo, local_lo + num_local):
            g = slices[e][i0:i1, :]  # [I_r, H]
            u = slices[total_experts + e][i0:i1, :]
            out.append(torch.stack([g.t(), u.t()], dim=1))  # [H, 2, I_r]
        w = torch.stack(out, dim=0)  # [E_l, H, 2, I_r]
        return w.reshape(num_local, w.shape[1], 2 * i_per_rank)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_loader(
    local_lo: int, num_local: int, i_per_rank: int, tp_degree: int
) -> SafetensorsWeightLoader:
    """HF ``[down_0..down_{E-1}]`` ([H, I] each) -> ``[E_local, I_r, H]``."""

    def transform(slices, rank):
        tp_sub = rank % tp_degree
        i0, i1 = tp_sub * i_per_rank, (tp_sub + 1) * i_per_rank
        return torch.stack(
            [slices[e][:, i0:i1].t() for e in range(local_lo, local_lo + num_local)],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)


# ---------------------------------------------------------------------------
# MoE block
# ---------------------------------------------------------------------------


class Qwen3OmniMoeBlock(nn.Module):
    """Qwen3-MoE sparse block with the pre-MoE RMSNorm folded in.

    Routing: softmax over all experts -> top-k -> renormalize (norm_topk_prob)
    -> post-scale the expert outputs. No shared expert, no biases.
    """

    def __init__(self, config: Qwen3OmniThinkerTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        (
            self.ep_degree,
            self.ep_rank,
            self.ep_tp_group,
            self.tp_degree,
            self.tp_group,
        ) = _moe_parallel_layout()
        self.moe_group = self.tp_group
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.total_num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.rms_norm_eps = config.rms_norm_eps
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree
        self.block_size = int(os.environ.get("QWEN3_OMNI_MOE_BLOCK", "256"))

        self.post_attention_layernorm = Qwen3VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, self.dtype
        )
        # Router replicated on every rank (not EP-sharded): [E, H].
        self.router_weight = nn.Parameter(
            torch.empty(self.total_num_experts, self.hidden_size, dtype=self.dtype)
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )
        lo = self.ep_rank * self.num_local_experts
        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_loader(
                self.total_num_experts,
                lo,
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.tp_degree,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_loader(
                lo, self.num_local_experts, self.intermediate_size_per_rank, self.tp_degree
            ),
        )

    def checkpoint_mappings(self, our: str, hf: str) -> dict:
        E = self.total_num_experts
        return {
            f"{our}.post_attention_layernorm.weight": f"{hf}.post_attention_layernorm.weight",
            f"{our}.router_weight": f"{hf}.mlp.gate.weight",
            f"{our}.gate_up_proj_weight": [
                f"{hf}.mlp.experts.{e}.gate_proj.weight" for e in range(E)
            ]
            + [f"{hf}.mlp.experts.{e}.up_proj.weight" for e in range(E)],
            f"{our}.down_proj_weight": [f"{hf}.mlp.experts.{e}.down_proj.weight" for e in range(E)],
        }

    # -- FP8 experts -----------------------------------------------------------

    fp8 = False
    FP8_MAX = 240.0  # trn2 float8_e4m3 range (the bytes are stored as torch float8_e4m3fn)

    def quantize_experts_fp8(self) -> None:
        """Per-output-channel FP8 e4m3 routed experts, used by both prefill (moe_cte
        shard_on_block scales [E, 1, 2I] / [E, 1, H]) and the decode megakernel.
        Quantized on the host (eager strided ops are not supported on the device)."""
        dev = self.gate_up_proj_weight.device
        gu = self.gate_up_proj_weight.detach().cpu().float()  # [EL, H, 2I]
        s_gu = (gu.abs().amax(dim=1, keepdim=True) / self.FP8_MAX).clamp_min(1e-12)  # [EL, 1, 2I]
        q_gu = (gu / s_gu).clamp(-self.FP8_MAX, self.FP8_MAX).to(torch.float8_e4m3fn)
        dn = self.down_proj_weight.detach().cpu().float()  # [EL, I, H]
        s_dn = (dn.abs().amax(dim=1, keepdim=True) / self.FP8_MAX).clamp_min(1e-12)  # [EL, 1, H]
        q_dn = (dn / s_dn).clamp(-self.FP8_MAX, self.FP8_MAX).to(torch.float8_e4m3fn)
        del gu, dn
        self.gate_up_proj_weight = nn.Parameter(q_gu.to(dev), requires_grad=False)
        self.down_proj_weight = nn.Parameter(q_dn.to(dev), requires_grad=False)
        self.register_buffer("gate_up_scale", s_gu.contiguous().to(dev), persistent=False)
        self.register_buffer("down_scale", s_dn.contiguous().to(dev), persistent=False)
        self.fp8 = True

    def _prefill_moe_w8m(self, hidden_states, expert_affinities, padding_mask):
        """FP8 prefill MoE with the slot mapping built in-kernel (moe_prefill_w8m): only the
        per-expert counts and the [N, 2] block table are computed here."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.moe_prefill import moe_prefill_w8m
        from .kernels.thinker_decode_megakernel import KERNEL_SRC_TAG

        B, EL = 128, self.num_local_experts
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
        N = min(-(-T * min(self.top_k, EL) // B) + EL, T * min(self.top_k, EL))
        N += N % 2
        b = torch.arange(N, device=dev, dtype=torch.float32)
        e_b = (
            (cum.reshape(1, EL) <= b.reshape(N, 1)).to(torch.float32).sum(dim=1)
        )  # [N] expert, EL = empty
        onehot = e_b.reshape(N, 1) == torch.arange(EL, device=dev, dtype=torch.float32).reshape(
            1, EL
        )
        j_b = b - (onehot.to(torch.float32) * excl.reshape(1, EL)).sum(dim=1)
        off = torch.where(
            e_b < EL, e_b * (T // B) + j_b, torch.full_like(e_b, EL * (T // B))
        )  # list row
        tab = torch.stack([e_b, off], dim=1).to(torch.int32)
        n_real = cum[EL - 1 : EL].to(torch.int32)
        S = int(os.environ.get("QWEN3_OMNI_MOE_W8_STATIC", "16" if T <= 128 else "32"))
        S = min(S - S % 2, N)
        # both cores MUST run the same number of tail iterations (else the collectives hang)
        nt = ((n_real - S + 1) // 2).clamp(min=0)
        tail = torch.cat([nt, nt]).reshape(1, 2).to(torch.int32)
        out = wrap_nki(moe_prefill_w8m)[get_logical_nc_config()](
            hidden=hidden_states.to(torch.bfloat16).contiguous(),
            aff_t=a_t,
            gate_up=self.gate_up_proj_weight,
            down=self.down_proj_weight,
            gu_scale=self.gate_up_scale,
            d_scale=self.down_scale,
            blk_tab=tab,
            tail_cnt=tail,
            static_blocks=S,
            src_tag=KERNEL_SRC_TAG,
        )
        return out[:T].to(hidden_states.dtype)

    def _prefill_moe_w8(
        self, hidden_states, aff_masked, token_position_to_id, block_to_expert, conditions
    ):
        """Local experts of the prefill on kernels/moe_prefill (FP8 weights fed to the PE,
        128-token blocks split across the two cores): ~3x faster than shard_on_i_hybrid."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.moe_prefill import moe_prefill_w8
        from .kernels.thinker_decode_megakernel import KERNEL_SRC_TAG

        B, EL = 128, self.num_local_experts
        T, H = hidden_states.shape
        tok = token_position_to_id.reshape(-1).to(torch.int32)
        cond = conditions.reshape(-1).to(torch.int32)
        b2e = block_to_expert.reshape(-1).to(torch.int32)
        N = tok.shape[0] // B
        if N % 2:  # blocks are processed in pairs (core 0 | core 1)
            tok = torch.nn.functional.pad(tok, (0, B), value=-1)
            cond = torch.nn.functional.pad(cond, (0, 1), value=0)
            b2e = torch.nn.functional.pad(b2e, (0, 1), value=0)
            N += 1
        # empty blocks get the out-of-range expert EL: their weight loads are skipped
        b2e = torch.where(cond > 0, b2e, torch.full_like(b2e, EL))
        slot_e = b2e.reshape(N, 1).expand(N, B).reshape(-1)
        real = tok >= 0
        idx = tok.clamp(min=0) * EL + slot_e.clamp(max=EL - 1)
        aff = aff_masked.reshape(-1)[idx.to(torch.int64)].to(torch.float32)
        aff = torch.where(real, aff, torch.zeros_like(aff))
        # unrolled blocks: an empty one costs its compute (~19 us), a tail block ~8 us extra.
        # Long prompts hit all 32 local experts; 1.4k tokens: S=32 132 ms vs S=16 144 ms,
        # 100 tokens (128 bucket): S=16 48 ms vs S=32 57 ms
        S = int(os.environ.get("QWEN3_OMNI_MOE_W8_STATIC", "16" if T <= 128 else "32"))
        S = min(S - S % 2, N)
        n_real = cond.sum().reshape(1)
        # the same trip count on both cores (a fori_loop with different counts on the two cores
        # of an LNC=2 kernel hangs); core 1's extra block, if any, is an empty one
        nt = ((n_real - S + 1) // 2).clamp(min=0)
        tail = torch.cat([nt, nt]).reshape(1, 2)
        out = wrap_nki(moe_prefill_w8)[get_logical_nc_config()](
            hidden=hidden_states.to(torch.bfloat16).contiguous(),
            aff_blk=aff.reshape(N, B).contiguous(),
            gate_up=self.gate_up_proj_weight,
            down=self.down_proj_weight,
            gu_scale=self.gate_up_scale,
            d_scale=self.down_scale,
            tok_ids=tok.reshape(N, B).contiguous(),
            blk_exp=b2e.reshape(N, 1).contiguous(),
            tail_cnt=tail.to(torch.int32).contiguous(),
            block_size=B,
            static_blocks=S,
            src_tag=KERNEL_SRC_TAG,
        )
        return out[:T].to(
            hidden_states.dtype
        )  # rows [0, T): the two cores' partials summed in-kernel

    # -- helpers --------------------------------------------------------------

    def _ep_rank_tensor(self) -> torch.Tensor:
        """``[[ep_rank]]`` as a runtime graph input (one NEFF for all ranks)."""
        if self.ep_degree <= 1:
            return torch.zeros((1, 1), dtype=torch.int32, device=self.gate_up_proj_weight.device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_local_experts, self.hidden_size, 2, self.intermediate_size_per_rank
        )

    # -- forward --------------------------------------------------------------

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, is_decode: bool
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        if is_decode:
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Fused RMSNorm + router top-k + experts (all-expert over local experts
        under EP), then all-reduce across the EP/TP group."""
        use_all_experts = self.ep_degree > 1
        out = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=self.post_attention_layernorm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self._gate_up_4d(),
            expert_down_weights=self.down_proj_weight,
            rank_id=self._ep_rank_tensor() if use_all_experts else None,
            top_k=self.top_k,
            eps=self.rms_norm_eps,
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True,
            norm_topk_prob=self.norm_topk_prob,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.reshape(hidden_states.shape)
        if self.moe_group.world_size > 1:
            out = self.moe_group.all_reduce(out)
        return out

    def forward_prefill(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """SP input -> router -> all-gather -> blockwise MoE (local experts) ->
        reduce-scatter back to SP."""
        hidden_states = self.post_attention_layernorm(hidden_states)
        expert_affinities = NF.router(
            hidden_states=hidden_states,
            router_weights=self.router_weight.T,
            top_k=self.top_k,
            activation="softmax",
            computation_dtype=torch.float32,
        )
        if self.tp_group.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        if self.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

            ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
            local_expert_indices = (
                torch.arange(self.num_local_experts, device=hidden_states.device, dtype=torch.int32)
                + ep_rank * self.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )

        impl_name = os.environ.get("QWEN3_OMNI_MOE_CTE_IMPL") or (
            "w8m" if self.fp8 else "shard_on_block"
        )
        if impl_name == "w8m":
            output = self._prefill_moe_w8m(hidden_states, expert_affinities, padding_mask)
            if self.moe_group.world_size > 1:
                output = self.moe_group.reduce_scatter(output, dim=0)
            return output
        w8 = impl_name == "w8"
        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.top_k,
            block_size=128 if w8 else self.block_size,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )
        # nkilib bwmm_shard_on_block accepts FP8 scales but ignores them (placeholder in
        # 0.32), so FP8 prefill uses shard_on_i, which implements per-channel W8A16.
        # shard_on_i_hybrid: a static loop over the first blocks, then a dynamic loop that
        # stops at the last real block, so the worst-case padding blocks (~2/3 of N at
        # 2048 tokens) cost nothing: 1.4k-token prefill 296 -> 190 ms on trn2.
        if w8:
            output = self._prefill_moe_w8(
                hidden_states,
                expert_affinities_masked,
                token_position_to_id,
                block_to_expert,
                conditions,
            )
            if self.moe_group.world_size > 1:
                output = self.moe_group.reduce_scatter(output, dim=0)
            return output
        hybrid = impl_name == "shard_on_i_hybrid"
        extra = {}
        if hybrid:
            # The hybrid kernel runs num_static_block blocks unconditionally, then a dynamic
            # loop up to sum(conditions): real blocks are contiguous at the front (per-expert
            # cumsum layout), so worst-case padding blocks cost nothing. conditions needs a
            # trailing 0.
            conditions = torch.nn.functional.pad(conditions.to(torch.int32), (0, 1), value=0)
            # static blocks = frac x the balanced per-rank block count of this bucket
            frac = float(os.environ.get("QWEN3_OMNI_MOE_STATIC_FRAC", "0.5"))
            n_tok = hidden_states.shape[0]
            extra["num_static_block"] = int(
                frac * n_tok * self.top_k / (max(self.ep_degree, 1) * self.block_size)
            )
        output = NF.moe_cte(
            implementation=getattr(MoECTEImplementation, impl_name),
            conditions=conditions,
            **extra,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            gate_up_proj_scale=self.gate_up_scale if self.fp8 else None,
            down_proj_scale=self.down_scale if self.fp8 else None,
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        if self.moe_group.world_size > 1:
            output = self.moe_group.reduce_scatter(output, dim=0)
        return output


# ---------------------------------------------------------------------------
# Decoder layer / backbone
# ---------------------------------------------------------------------------


class Qwen3OmniThinkerDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3OmniThinkerTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Qwen3VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen3VLTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen3OmniMoeBlock(config, layer_idx)

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata=None):
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states
        # The MoE block applies post_attention_layernorm itself (fused in decode).
        hidden_states = hidden_states + self.mlp(hidden_states, positions, is_decode)
        return hidden_states


class Qwen3OmniThinkerTextModel(Qwen3VLTextBackboneForwardMixin, nn.Module):
    def __init__(self, config: Qwen3OmniThinkerTextConfig):
        super().__init__()
        self._init_backbone_common(config, Qwen3OmniThinkerDecoderLayer)
        self.use_decode_megakernel = os.environ.get("QWEN3_OMNI_DECODE_MEGAKERNEL", "1") != "0"
        # Talker input: hidden state after this many layers (0 = not needed).
        self.aux_hidden_layer = 0
        # Prefill capture of the input of layer ``capture_layer`` (the talker's
        # accept_hidden_layer) for every prompt position, kept on device so the
        # co-located speech runtime can read the multimodal rows. 0 disables.
        self.capture_layer = int(os.environ.get("QWEN3_OMNI_CAPTURE_LAYER", "24"))
        self.capture_rows = 0

    def prepare_capture_buffer(self, device) -> None:
        """Prefill capture buffer indexed by thinker KV-cache slot.

        Rows ``[0, n_slots)`` mirror the paged KV pool (a token's row is its KV slot,
        unique across all live requests, so concurrent prefills never collide), the
        last row absorbs padding writes. The worker maps a request's prompt positions
        to slots through its block table.
        """
        if not self.capture_layer:
            return
        from vllm.config import get_current_vllm_config

        n = int(os.environ.get("QWEN3_OMNI_CAPTURE_ROWS", "0"))
        if not n:
            try:
                vc = get_current_vllm_config()
                bs = int(vc.cache_config.block_size)
                nb = vc.cache_config.num_gpu_blocks_override
                if nb:
                    n = int(nb) * bs
                else:
                    n = (
                        int(vc.model_config.max_model_len) * int(vc.scheduler_config.max_num_seqs)
                        + 64 * bs
                    )
            except Exception:  # noqa: BLE001
                n = 8192
        self.capture_rows = n
        # Padding tokens each get their own scratch row past the slot rows: writes that all
        # hit one scratch row serialize (measured ~0.3 ms per padded token in a 2048 bucket).
        try:
            n_pad = int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)
        except Exception:  # noqa: BLE001
            n_pad = 2048
        self.capture_pad_rows = max(1, n_pad)
        try:
            self.capture_block_size = int(get_current_vllm_config().cache_config.block_size)
        except Exception:  # noqa: BLE001
            self.capture_block_size = 32
        self.register_buffer(
            "aux_hidden_buf",
            torch.zeros(
                n + self.capture_pad_rows,
                self.config.hidden_size,
                dtype=self.config.torch_dtype,
                device=device,
            ),
            persistent=False,
        )

    def _forward_prefill_capture(
        self,
        input_ids,
        positions,
        rotary_position_ids,
        attn_metadata,
        rank,
        encoder_embedding_buffer,
        encoder_slot_mapping,
    ):
        """The backbone prefill loop (Qwen3VLTextBackboneForwardMixin.forward) plus the
        layer-input capture for the talker."""
        from vllm_neuron.functional.merge_multimodal_embeddings import merge_multimodal_embeddings

        hidden_states = self.embed_tokens(input_ids, scatter_tokens=True, rank=rank)
        deepstack = None
        if encoder_embedding_buffer is not None and encoder_slot_mapping is not None:
            hidden_states, deepstack = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )
        position_embeddings = self.rotary_emb(
            rotary_position_ids, device=hidden_states.device, dtype=hidden_states.dtype
        )
        # Capture rows = the tokens' KV slots (padding: -1 / out of range -> scratch row).
        n_tok = positions.shape[-1]  # == the all-gathered sequence length
        slots = attn_metadata["layers.0.self_attn"]["slot_mapping"].reshape(-1).to(torch.int64)
        if slots.shape[0] < n_tok:
            slots = torch.nn.functional.pad(slots, (0, n_tok - slots.shape[0]), value=-1)
        slots = slots[:n_tok]
        # padding -> a distinct scratch row per token position (no write-write conflicts)
        scratch = (
            self.capture_rows
            + torch.arange(n_tok, device=slots.device, dtype=slots.dtype) % self.capture_pad_rows
        )
        real = (slots >= self.capture_block_size) & (
            slots < self.capture_rows
        )  # block 0 is vLLM's null (padding) block
        capture_rows = torch.where(real, slots, scratch)
        for layer_idx, decoder_layer in enumerate(self.layers):
            if layer_idx == self.capture_layer:
                # Sequence-parallel shards -> full sequence; padded tokens (index past
                # the last real position) go to the scratch row.
                # NKI row scatter (torch index_copy_ cost 45-350 ms per prefill on device).
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
                from qwen3_omni_neuron.kernels.capture_scatter import capture_scatter
                from vllm_neuron.utils.hardware_config import get_logical_nc_config

                full = self.tp_group.all_gather(hidden_states, dim=0)
                dep = wrap_nki(capture_scatter)[get_logical_nc_config()](
                    buf=self.aux_hidden_buf,
                    src=full.to(self.aux_hidden_buf.dtype).contiguous(),
                    rows=capture_rows.to(torch.int32).view(-1, 1).contiguous(),
                )
                hidden_states = hidden_states + dep.to(
                    hidden_states.dtype
                )  # zeros: orders the write
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
            if deepstack is not None and layer_idx < deepstack.shape[0]:
                hidden_states = hidden_states + deepstack[layer_idx]
        hidden_states = self.norm(hidden_states)
        return self.tp_group.all_gather(hidden_states, dim=0)

    def prepare_decode_megakernel(self) -> None:
        """Build the decode-layout copies the megakernel reads (after loading).

        The router is stored ``[E, H]`` for prefill; the kernel reads ``[H, E]``.
        The MoE RMSNorm gamma is read as fp32 ``[1, H]``. Both are tiny
        (~25 MB per rank in total), so keep them resident instead of
        re-materializing them every step.
        """
        # Eager strided copies are not supported on the Neuron device, so build
        # the copies on the host and move them back.
        for layer in self.layers:
            mlp = layer.mlp
            dev = mlp.router_weight.device
            router_t = mlp.router_weight.detach().cpu().t().contiguous()
            gamma = mlp.post_attention_layernorm.weight.detach().cpu()
            mlp.register_buffer("router_weight_t", router_t.to(dev), persistent=False)
            mlp.register_buffer(
                "ln2_gamma_f32",
                gamma.to(torch.float32).reshape(1, -1).contiguous().to(dev),
                persistent=False,
            )

    def forward(
        self,
        input_ids,
        positions,
        rotary_position_ids,
        attn_metadata=None,
        rank=None,
        encoder_embedding_buffer=None,
        encoder_slot_mapping=None,
    ):
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        if is_prefill and self.capture_layer and hasattr(self, "aux_hidden_buf"):
            return self._forward_prefill_capture(
                input_ids,
                positions,
                rotary_position_ids,
                attn_metadata,
                rank,
                encoder_embedding_buffer,
                encoder_slot_mapping,
            )
        if is_prefill or not self.use_decode_megakernel:
            return super().forward(
                input_ids,
                positions,
                rotary_position_ids,
                attn_metadata=attn_metadata,
                rank=rank,
                encoder_embedding_buffer=encoder_embedding_buffer,
                encoder_slot_mapping=encoder_slot_mapping,
            )
        hidden_states, _ = self._forward_decode_megakernel(
            input_ids, positions, rotary_position_ids, attn_metadata, rank
        )
        return hidden_states

    def _forward_decode_megakernel(
        self, input_ids, positions, rotary_position_ids, attn_metadata, rank
    ):
        """All decoder layers in one NKI kernel; returns (normed hidden, aux)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from qwen3_omni_neuron.kernels.thinker_decode_megakernel import (
            KERNEL_SRC_TAG,
            layer_kwargs,
            qwen3_omni_thinker_decode,
        )
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        position_embeddings = self.rotary_emb(
            rotary_position_ids, device=hidden_states.device, dtype=hidden_states.dtype
        )
        meta = attn_metadata["layers.0.self_attn"]
        block_table = meta["block_table_tensor"]
        slot_mapping = meta["slot_mapping"]
        B = block_table.shape[0]
        T, H = hidden_states.shape
        S = T // B

        attn0 = self.layers[0].self_attn
        cos_k, sin_k = attn0._decode_cos_sin(position_embeddings, B, S)
        kv_heads_local = attn0.v_cache.shape[1]
        # One KV head per rank makes vLLM's shared block table the kernel's
        # per-head table as is (see attention_decode._to_kernel_kv_mapping).
        assert kv_heads_local == 1, (
            f"decode megakernel expects 1 kv head/rank, got {kv_heads_local}"
        )
        q_heads_local = attn0.qkv_proj_weight.shape[1] // attn0.head_dim - 2 * kv_heads_local
        triu = torch.triu(torch.ones(S, S, dtype=torch.float32, device=hidden_states.device))
        attention_mask = triu[:, None, None, :].expand(S, B, q_heads_local, S).contiguous()

        mlp0 = self.layers[0].mlp
        if mlp0.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

            ep_rank = get_neuron_ep_group().rank_in_group_tensor
        else:
            ep_rank = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
        ep_offset = (
            (ep_rank.reshape(1, 1).to(torch.float32) * float(mlp0.num_local_experts))
            .expand(128, 1)
            .contiguous()
        )

        layers = self.layers
        per_layer = {
            "ln1_gamma": [li.input_layernorm.weight.view(1, H) for li in layers],
            "W_qkv": [li.self_attn.qkv_proj_weight for li in layers],
            "q_norm": [li.self_attn.q_layernorm.weight.view(-1, 1) for li in layers],
            "k_norm": [li.self_attn.k_layernorm.weight.view(-1, 1) for li in layers],
            "W_out": [li.self_attn.o_proj_weight for li in layers],
            "ln2_gamma": [li.mlp.ln2_gamma_f32 for li in layers],
            "router_w": [li.mlp.router_weight_t for li in layers],
            "expert_gate_up": [li.mlp._gate_up_4d() for li in layers],
            "expert_down": [li.mlp.down_proj_weight for li in layers],
            "K_cache": [li.self_attn.k_cache for li in layers],
            "V_cache": [li.self_attn.v_cache for li in layers],
        }
        if getattr(layers[0].mlp, "fp8", False):
            per_layer["expert_gate_up_scale"] = [
                li.mlp.gate_up_scale.view(li.mlp.num_local_experts, 2, -1) for li in layers
            ]
            per_layer["expert_down_scale"] = [
                li.mlp.down_scale.view(li.mlp.num_local_experts, -1) for li in layers
            ]
        out, aux = wrap_nki(qwen3_omni_thinker_decode)[get_logical_nc_config()](
            X=hidden_states.to(self.config.torch_dtype).view(B, S, H),
            cos=cos_k,
            sin=sin_k,
            active_blocks_table=block_table,
            attention_mask=attention_mask,
            pos_ids=positions.view(B, S).to(torch.float32),
            kv_cache_update_idx=slot_mapping.view(B, S).to(torch.uint32),
            ep_offset=ep_offset,
            replica_mesh=(tuple(self.tp_group.ranks),),
            eps=float(self.config.rms_norm_eps),
            softmax_scale=float(attn0.scaling),
            top_k=int(mlp0.top_k),
            aux_layer=int(self.aux_hidden_layer),
            moe_impl=_MK_MOE,
            sbuf_flow=_MK_SBUF,
            ar_mode=2,
            prefetch=_MK_PREFETCH,
            src_tag=KERNEL_SRC_TAG,
            **layer_kwargs(per_layer),
        )
        hidden_states = self.norm(out.view(T, H))
        return hidden_states, aux.view(T, H)


# ---------------------------------------------------------------------------
# Top-level thinker
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3OmniMoeThinkerMultiModalProcessor,
    info=Qwen3OmniMoeThinkerProcessingInfo,
    dummy_inputs=Qwen3OmniMoeThinkerDummyInputsBuilder,
)
class NeuronQwen3OmniThinkerForCausalLM(
    Qwen3VLGenerationMixin,
    nn.Module,
    SupportsMRoPE,
    SupportsEncoderWarmup,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
):
    """Thinker LM: text + audio in, text out (vision encoder not wired yet).

    The audio tower is Qwen3-ASR's Neuron encoder at Omni sizes; its
    ``embed_multimodal`` writes encoder outputs straight into the runner's
    on-device encoder cache, which the prefill merges at the audio placeholders.
    """

    supports_multimodal = True

    def __init__(self, config: Qwen3OmniThinkerConfig):
        super().__init__()
        import vllm_neuron.nn as neuron_nn
        from vllm_neuron.nn.sampler import Sampler
        from vllm_neuron.utils.weight_loader import sharding_weight_loader_with_padding

        self.config = config
        self.text_config = config.text_config
        self.mm_encoder_only = False
        self.visual = None
        self.audio_tower = None
        if config.audio_config is not None:
            from vllm_neuron.model.qwen3_asr.audio_encoder_bf16 import Qwen3ASREncoder

            self.audio_tower = Qwen3ASREncoder(config.audio_config)
        self.mm_language_model_only = self.audio_tower is None
        self._vision_pack_buffers = {}
        self.language_model = Qwen3OmniThinkerTextModel(config.text_config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or (
            nc is not None and nc.debug_logits_dir is not None
        )
        tc = config.text_config
        self.lm_head = neuron_nn.ColumnParallelLinear(
            tc.hidden_size,
            tc.vocab_size,
            bias=False,
            dtype=tc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1,
                shard_size=tc.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=0,
                padded_size=tc.hidden_size,
                unpadded_size=tc.hidden_size,
            ),
        )
        self.sampler = (
            Sampler(self.on_device_sampling_config, process_group=self.tp_group.device_group)
            if self.on_device_sampling_config is not None
            else None
        )
        self._check_generation_attrs()

    @classmethod
    def from_configs(cls, hf_config, text_neuron_config=None, encoder_neuron_config=None):
        return cls(
            Qwen3OmniThinkerConfig.from_configs(
                hf_config, text_neuron_config, encoder_neuron_config
            )
        )

    # -- encoders (runner hooks) -------------------------------------------------

    def get_encoder(self):
        return self.visual if self.visual is not None else self.audio_tower

    def build_encoder_synthetic_inputs(self, bucket, encoder_neuron_config, device):
        from vllm_neuron.model.qwen3_asr.model_bf16 import (
            Qwen3ASRForConditionalGeneration as _ASR,
        )

        return _ASR.build_encoder_synthetic_inputs(self, bucket, encoder_neuron_config, device)

    def embed_multimodal(self, encoder_cache=None, mm_hashes=None, **kwargs):
        if kwargs.get("input_audio_features") is not None:
            from vllm_neuron.model.qwen3_asr.model_bf16 import (
                Qwen3ASRForConditionalGeneration as _ASR,
            )

            if self.audio_tower is None:
                raise ValueError(
                    "audio input needs an encoder_neuron_config (audio tower not built)"
                )
            return _ASR.embed_multimodal(
                self, encoder_cache=encoder_cache, mm_hashes=mm_hashes, **kwargs
            )
        raise NotImplementedError("Qwen3-Omni on Neuron: image/video inputs are not wired yet.")

    @classmethod
    def get_max_encoder_embed_budget(cls, hf_config, encoder_neuron_config):
        from vllm_neuron.model.qwen3_asr.factory import Qwen3ASRForConditionalGeneration as _F
        from vllm_neuron.model.qwen3_asr.utils.audio_preprocessing import (
            get_max_real_tokens_per_block,
        )

        budget = _F.get_max_encoder_embed_budget(hf_config, encoder_neuron_config)
        if budget is None:
            return None
        # The scheduler caps encoder *tokens* per step at this budget, but the encoder packs
        # each clip into its own blocks (a segment never crosses a block), so every clip can
        # waste up to one block. Reserve one block per clip that can share a step (one audio
        # per prompt x max_num_seqs), so any admitted mix fits the largest bucket. Without it,
        # e.g. 3 clips of ~9.5 s (within the token budget) need 6 blocks > bucket 4 and the
        # worker raises in plan_audio_blocks, taking the whole server down.
        per_block = get_max_real_tokens_per_block(
            hf_config, encoder_neuron_config.encoder_attention_block_size
        )
        reserve = int(os.environ.get("QWEN3_OMNI_AUDIO_CLIPS_PER_STEP", "4"))
        max_blocks = max(encoder_neuron_config.num_encoder_input_buckets)
        if max_blocks <= reserve:
            logger.warning(
                "Qwen3-Omni: largest audio encoder bucket (%d blocks) <= %d clips per step; concurrent "
                "long clips can overflow it. Add a bucket of >= %d blocks.",
                max_blocks,
                reserve,
                2 * reserve,
            )
            return budget
        return (max_blocks - reserve) * per_block

    @classmethod
    def get_encoder_cache_block_size(cls, hf_config, encoder_neuron_config):
        from vllm_neuron.model.qwen3_asr.factory import Qwen3ASRForConditionalGeneration as _F

        return _F.get_encoder_cache_block_size(hf_config, encoder_neuron_config)

    @classmethod
    def get_encoder_cache_blocks_needed(cls, hf_config, encoder_neuron_config, encoder_cache_size):
        from vllm_neuron.model.qwen3_asr.factory import Qwen3ASRForConditionalGeneration as _F

        return _F.get_encoder_cache_blocks_needed(
            hf_config, encoder_neuron_config, encoder_cache_size
        )

    # -- M-RoPE ---------------------------------------------------------------

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """Text and audio M-RoPE: the three axes share sequential positions.

        Qwen3-Omni gives audio tokens sequential positions on all three axes
        (HF ``get_rope_index``), so text+audio prompts are a plain arange.
        Image/video (time-scaled grids, audio-in-video interleave) are not wired.
        """
        for f in mm_features or ():
            if getattr(f, "modality", "audio") != "audio":
                raise NotImplementedError(
                    "Qwen3-Omni on Neuron: image/video inputs are not wired yet."
                )
        n = len(input_tokens)
        return torch.arange(n, dtype=torch.int64).unsqueeze(0).expand(3, -1).clone(), 0

    # -- weights ----------------------------------------------------------------

    def checkpoint_mappings(self) -> dict:
        mappings = {}
        for i, layer in enumerate(self.language_model.layers):
            hf = f"{HF_THINKER_PREFIX}.layers.{i}"
            our = f"language_model.layers.{i}"
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
            mappings[f"{our}.self_attn.q_layernorm.weight"] = f"{hf}.self_attn.q_norm.weight"
            mappings[f"{our}.self_attn.k_layernorm.weight"] = f"{hf}.self_attn.k_norm.weight"
            mappings[f"{our}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings.update(layer.mlp.checkpoint_mappings(f"{our}.mlp", hf))
        mappings["language_model.embed_tokens.weight"] = f"{HF_THINKER_PREFIX}.embed_tokens.weight"
        mappings["language_model.norm.weight"] = f"{HF_THINKER_PREFIX}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{HF_THINKER_PREFIX}.embed_tokens.weight"
            if self.text_config.tie_word_embeddings
            else "thinker.lm_head.weight"
        )
        return mappings

    def load_weights(self, checkpoint_path, device, cache_dir=None) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self.checkpoint_mappings(),
            device,
            strict=False,
        ).state_dict
        dtype = self.text_config.torch_dtype
        for name, t in rank_sharded.items():
            if t.dtype != dtype:
                rank_sharded[name] = t.to(dtype)
        missing, _ = self.load_state_dict(rank_sharded, strict=False, assign=True)
        # Encoder towers load their own weights below.
        missing = [
            m
            for m in missing
            if "inv_freq" not in m and not m.startswith(("audio_tower.", "visual."))
        ]
        if missing:
            raise RuntimeError(f"Qwen3-Omni thinker: unloaded parameters {missing[:8]}")
        if os.environ.get("QWEN3_OMNI_FP8", "1") == "1":
            t0 = __import__("time").time()
            for layer in self.language_model.layers:
                layer.mlp.quantize_experts_fp8()
            logger.info(
                "Qwen3-Omni thinker: FP8 routed experts (%.1fs)", __import__("time").time() - t0
            )
        self.language_model.prepare_decode_megakernel()
        self.language_model.prepare_capture_buffer(device)
        if self.audio_tower is not None:
            # thinker.audio_tower.* (encoder TP group, CPU-side then moved by the runner)
            self.audio_tower.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
