# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni-30B-A3B thinker text decoder on Neuron (per-layer path).

Architecture: 48 x [RMSNorm -> GQA attention (32q/4kv, QK-norm, interleaved
M-RoPE) -> residual -> Qwen3-MoE (128 experts, top-8, softmax + renorm,
SwiGLU, I=768) -> residual] -> RMSNorm -> LM head.

Parallelism on one trn2 chip (4 logical cores, LNC=2):
  * attention: TP4 (8 q heads + 1 kv head per rank), SP layout in prefill
  * MoE: EP4 (32 local experts per rank, full I=768), router replicated
  * LM head: vocab-sharded column-parallel + on-device sampling

Prefill runs layer by layer (routed experts: ``kernels/moe_prefill.py``). Decode runs all
48 layers in one fused NKI megakernel (``kernels/thinker_decode_megakernel.py``) with
in-kernel TP/EP all-reduces.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
from vllm.distributed.parallel_state import get_tp_group
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm_neuron import functional as NF
from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsEncoderWarmup,
    SupportsMaxPixels,
    SupportsMRoPE,
    SupportsSpatialMerge,
)
from vllm_neuron.model.qwen3_vl.model_bf16 import (
    Qwen3VLTextAttention,
    Qwen3VLTextRMSNorm,
)
from vllm_neuron.model.qwen3_vl.model_common import (
    Qwen3VLGenerationMixin,
    Qwen3VLTextBackboneForwardMixin,
    _vision_pack_buffers,
)
from vllm_neuron.model.qwen3_vl.vision_encoder_bf16 import Qwen3VLVisionModel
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

from .config import (
    Qwen3OmniThinkerConfig,
    Qwen3OmniThinkerTextConfig,
    audio_embed_budget,
    audio_encoder_neuron_config,
)

logger = logging.getLogger(__name__)

# Routed experts are FP8 e4m3 with per-output-channel scales (W8A16), quantized at load. Prefill
# MoE: kernels/moe_prefill.py; decode: the whole-model megakernel (thinker_decode_megakernel.py,
# ep_moe_v3 experts, SBUF-resident residual stream, next-layer weight prefetch).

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
# Attention with an optional FP8 KV cache
# ---------------------------------------------------------------------------

# FP8 KV (kv_cache_dtype fp8 + neuron_config fp8_packed_kv): cache = clamp(x) in e4m3 (trn2 range
# +-240) with unit scales. HF thinker on audio + text prompts: max |K| (post QK-norm + RoPE) 144,
# max |V| 13.6 over the 48 layers, so no scaling is needed to stay in range (a V scale would also
# have to be divided out of every layer's O-proj in decode).


def _speech_enabled() -> bool:
    from vllm.config import get_current_vllm_config

    ac = getattr(get_current_vllm_config(), "additional_config", None) or {}
    return bool((ac.get("qwen3_omni_speech") or {}).get("enable", False))


def _thinker_hf(hf_config):
    return getattr(hf_config, "thinker_config", hf_config)


class _SlicedCache:
    """An encoder cache whose ``allocate`` returns blocks already reserved for the item.

    ``_embed_vision`` reserves a long video's blocks once and encodes it in frame runs;
    each run's ``allocate`` call gets that run's slice. Everything else is the real cache.
    """

    def __init__(self, cache, block_ids):
        self._cache, self._block_ids = cache, list(block_ids)

    def allocate(self, mm_hash, tokens_per_block):
        assert len(tokens_per_block) == len(self._block_ids), (
            len(tokens_per_block),
            len(self._block_ids),
        )
        return self._block_ids

    def __getattr__(self, name):
        return getattr(self._cache, name)


def _omni_mrope(config):
    """vLLM-Omni's ``get_mrope_input_positions`` bound to a shim with this config's fields."""
    import types

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration as _VO,
    )

    vc = config.vision_config
    shim = types.SimpleNamespace(
        config=types.SimpleNamespace(
            vision_config=types.SimpleNamespace(
                spatial_merge_size=vc.spatial_merge_size if vc is not None else 2
            ),
            position_id_per_seconds=config.position_id_per_seconds,
        )
    )
    for name in (
        "_compute_audio_token_count",
        "_get_audio_for_video_mapping",
        "iter_mm_features",
        "_compute_interleaved_positions",
    ):
        setattr(shim, name, types.MethodType(getattr(_VO, name), shim))
    return types.MethodType(_VO.get_mrope_input_positions, shim)


class Qwen3OmniVisionModel(Qwen3VLVisionModel):
    """Qwen3-VL's Neuron vision tower with the Qwen3-Omni checkpoint names.

    Same architecture (27 blocks, deepstack mergers after blocks 8/16/24). The checkpoint
    keeps it at ``thinker.visual.*`` and names the mergers ``merger.{ln_q, mlp.0, mlp.2}``
    and ``merger_list.j.*`` (Qwen3-VL: ``linear_fc1/fc2/norm``, ``deepstack_merger_list``).
    """

    @staticmethod
    def build_weight_mappings(depth, deepstack_visual_indexes):
        vl = Qwen3VLVisionModel.build_weight_mappings(depth, deepstack_visual_indexes)
        rename = [
            ("model.visual.deepstack_merger_list.", "thinker.visual.merger_list."),
            ("model.visual.", "thinker.visual."),
        ]
        sub = [(".linear_fc1.", ".mlp.0."), (".linear_fc2.", ".mlp.2."), (".norm.", ".ln_q.")]
        out = {}
        for ours, key in vl.items():
            for a, b in rename:
                if key.startswith(a):
                    key = b + key[len(a) :]
                    break
            if ".merger" in key:
                for a, b in sub:
                    key = key.replace(a, b)
            out[ours] = key
        return out


def _is_fp8(t) -> bool:
    return t is not None and t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


class Qwen3OmniThinkerAttention(Qwen3VLTextAttention):
    """``Qwen3VLTextAttention`` plus an FP8 KV cache: prefill quantizes K / V on write (K in
    the packed layout ``[blocks, 1, block / 2, d, 2]`` the segmented-prefill and decode kernels
    read). The decode path is the thinker megakernel (``fp8_packed`` + unit k / v scales).

    Packed K is written as whole token pairs with one plain ``index_put_``. A prefill chunk
    starts on a KV block boundary (segmented prefill needs that, and the scheduler aligns
    cut chunks), so rows ``2i, 2i + 1`` are one pair. The lane after an odd last token is a
    future position: decode writes it before any read. vllm-neuron's ``scatter_packed_k``
    gathers the cache to merge half pairs; with both FP8 caches updated in the graph, that
    makes the compiler copy the whole K and V pools on every prefill (+25 ms at 512 rows,
    16385 blocks: 6.4 GB extra HBM read and write)."""

    @property
    def kv_fp8(self) -> bool:
        return _is_fp8(self.k_cache)

    @property
    def fp8_packed(self) -> bool:
        return self.kv_fp8 and self.k_cache.dim() == self.v_cache.dim() + 1

    def forward_prefill(self, hidden_states, positions, position_embeddings, attn_metadata=None):
        if attn_metadata is None or not self.kv_fp8:
            return super().forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        from vllm_neuron.model.kv_cache import paged_slot_indices
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX, validate_fp8_segmented_supported

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            cos_cache=torch.cat((cos, cos), dim=-1).unsqueeze(0),
            sin_cache=torch.cat((sin, sin), dim=-1).unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.unsqueeze(0),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        nh, nkh, d = (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.head_dim,
        )
        q = q.view(tokens, nh, d).transpose(0, 1)
        k = k.view(tokens, nkh, d).transpose(0, 1)
        v = v.view(tokens, nkh, d).transpose(0, 1)

        md = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping, block_size = md["slot_mapping"], md["block_size"]
        kv_segment_size = md.get("kv_segment_size")
        blk, off = paged_slot_indices(slot_mapping, block_size, self.k_cache.shape[0])
        dt = self.k_cache.dtype
        k_q = k.reshape(-1, d).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(dt)
        v_q = v.reshape(-1, d).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(dt)
        heads = torch.arange(nkh, dtype=torch.long, device=hidden_states.device)
        heads = heads.repeat_interleave(slot_mapping.shape[0])
        blk, off = blk.repeat(nkh), off.repeat(nkh)
        self.v_cache.index_put_((blk, heads, off), v_q)
        if self.fp8_packed:  # whole pairs [d, 2] at (block, head, position // 2)
            k_pairs = k_q.view(-1, 2, d).transpose(1, 2).contiguous()
            self.k_cache.index_put_((blk[0::2], heads[0::2], off[0::2] // 2), k_pairs)
        else:
            self.k_cache.index_put_((blk, heads, off), k_q)

        if kv_segment_size:
            validate_fp8_segmented_supported(True, self.fp8_packed)
            attn = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
                allow_vector_exp=False,
            )
        else:  # one-shot prefill: attend over this chunk's bf16 K / V
            g = self.num_key_value_groups
            attn = NF.flash_attention(
                q.transpose(1, 2),
                k.repeat_interleave(g, dim=0).transpose(1, 2),
                v.repeat_interleave(g, dim=0),
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )
        out = NF.o_proj(attn.to(self.dtype).unsqueeze(0), self.o_proj_weight).squeeze(0)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()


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

    FP8_MAX = 240.0  # trn2 float8_e4m3 range (the bytes are stored as torch float8_e4m3fn)

    def quantize_experts_fp8(self) -> None:
        """Per-output-channel FP8 e4m3 routed experts, used by both the prefill
        MoE kernel (scales [EL, 1, 2I] / [EL, 1, H]) and the decode megakernel.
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

    def _prefill_moe_w8m(self, hidden_states, expert_affinities, padding_mask):
        """FP8 prefill MoE with the slot mapping built in-kernel (moe_prefill_w8m)."""
        from .kernels.moe_prefill import routed_moe

        return routed_moe(
            hidden_states,
            expert_affinities,
            self.gate_up_proj_weight,
            self.down_proj_weight,
            self.gate_up_scale,
            self.down_scale,
            self.top_k,
            padding_mask,
        )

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

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # decode steps run in the megakernel (Qwen3OmniThinkerTextModel.forward)
        return self.forward_prefill(hidden_states.to(self.dtype), positions)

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

        output = self._prefill_moe_w8m(hidden_states, expert_affinities, padding_mask)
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
        self.self_attn = Qwen3OmniThinkerAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen3OmniMoeBlock(config, layer_idx)

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata=None):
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
        hidden_states = hidden_states + self.mlp(hidden_states, positions)
        return hidden_states


class Qwen3OmniThinkerTextModel(Qwen3VLTextBackboneForwardMixin, nn.Module):
    def __init__(self, config: Qwen3OmniThinkerTextConfig):
        super().__init__()
        self._init_backbone_common(config, Qwen3OmniThinkerDecoderLayer)
        # Talker input: hidden state after this many layers (0 = not needed).
        self.aux_hidden_layer = 0
        # Prefill capture of the input of layer ``capture_layer`` (the talker's
        # accept_hidden_layer) for every prompt position, kept on device so the
        # speech runtime can read the multimodal rows.
        self.capture_layer = 24
        self.capture_rows = 0

    def prepare_capture_buffer(self, device) -> None:
        """Prefill capture buffer indexed by thinker KV-cache slot.

        Rows ``[0, n_slots)`` mirror the paged KV pool (a token's row is its KV slot,
        unique across all live requests, so concurrent prefills never collide), the
        last row absorbs padding writes. The worker maps a request's prompt positions
        to slots through its block table.
        """
        from vllm.config import get_current_vllm_config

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
        if is_prefill and hasattr(self, "aux_hidden_buf"):
            return self._forward_prefill_capture(
                input_ids,
                positions,
                rotary_position_ids,
                attn_metadata,
                rank,
                encoder_embedding_buffer,
                encoder_slot_mapping,
            )
        if is_prefill:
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
        fp8_kw = {}
        if attn0.kv_fp8:  # unit scales (see KV FP8 note at Qwen3OmniThinkerAttention)
            one = torch.ones((1, 1), dtype=torch.float32, device=hidden_states.device)
            fp8_kw = {"fp8_packed": attn0.fp8_packed, "k_scale": one, "v_scale": one}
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
            moe_impl=3,
            sbuf_flow=1,
            ar_mode=2,
            prefetch=1,
            src_tag=KERNEL_SRC_TAG,
            **fp8_kw,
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
    SupportsSpatialMerge,
    SupportsMaxPixels,
):
    """Thinker LM: text + audio + image + video in, text out.

    The vision tower is Qwen3-VL's Neuron tower and the audio tower Qwen3-ASR's Neuron
    encoder, both at Omni sizes. Their ``embed_multimodal`` writes encoder outputs straight
    into the runner's on-device encoder cache, which the prefill merges at the placeholders
    (vision rows also carry the deepstack embeddings added after decoder layers 0-2).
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
        if config.vision_config is not None:
            self.visual = Qwen3OmniVisionModel(config.vision_config, dtype=torch.bfloat16)
            self._vision_pack_buffers = _vision_pack_buffers(config.vision_config.neuron_config)
        else:
            self._vision_pack_buffers = {}
        self.mm_language_model_only = self.audio_tower is None and self.visual is None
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
    #
    # Two towers share the runner's on-device encoder cache. Its rows are
    # ``out_hidden_size * (1 + len(deepstack_visual_indexes))`` wide (main embedding then
    # the three deepstack levels), the layout the Qwen3-VL text backbone reads at prefill.
    # * vision: the runner's encoder (``get_encoder``, ``encoder_neuron_config``: buckets
    #   in pre-merge patches); Qwen3-VL's Neuron tower and ``embed_multimodal``.
    # * audio: compiled and warmed by ``serving.Qwen3OmniSpeechWorker`` from
    #   ``audio_encoder_neuron_config`` (buckets in attention blocks). Its output projection
    #   is zero-padded to the row width, so audio rows carry zero deepstack terms.

    def get_encoder(self):
        return self.visual if self.visual is not None else self.audio_tower

    def build_encoder_synthetic_inputs(self, bucket, encoder_neuron_config, device):
        if self.visual is not None:
            return Qwen3VLGenerationMixin.build_encoder_synthetic_inputs(
                self, bucket, encoder_neuron_config, device
            )
        return self.build_audio_synthetic_inputs(bucket, encoder_neuron_config, device)

    def build_audio_synthetic_inputs(self, bucket, audio_neuron_config, device):
        from vllm_neuron.model.qwen3_asr.model_bf16 import (
            Qwen3ASRForConditionalGeneration as _ASR,
        )

        return _ASR.build_encoder_synthetic_inputs(self, bucket, audio_neuron_config, device)

    def embed_multimodal(self, encoder_cache=None, mm_hashes=None, **kwargs):
        if kwargs.get("input_audio_features") is not None:
            from vllm_neuron.model.qwen3_asr.model_bf16 import (
                Qwen3ASRForConditionalGeneration as _ASR,
            )

            if self.audio_tower is None:
                raise ValueError("audio input needs additional_config.audio_encoder_neuron_config")
            feats = kwargs.pop("input_audio_features")
            lens = kwargs.pop("audio_feature_lengths", None)
            mask = kwargs.pop("feature_attention_mask", None)
            lens = [int(v) for v in (lens.flatten() if lens is not None else mask.sum(-1)).tolist()]
            starts = [0]
            for n in lens:
                starts.append(starts[-1] + n)
            for a, b in self._audio_runs(lens):
                _ASR.embed_multimodal(
                    self,
                    input_audio_features=feats[:, starts[a] : starts[b]],
                    audio_feature_lengths=torch.tensor(lens[a:b]),
                    encoder_cache=encoder_cache,
                    mm_hashes=None if mm_hashes is None else list(mm_hashes[a:b]),
                    **kwargs,
                )
            return None
        if kwargs.get("pixel_values") is not None or kwargs.get("pixel_values_videos") is not None:
            if self.visual is None:
                raise ValueError("image/video input needs an encoder_neuron_config (vision)")
            vision_kw = {
                k: kwargs[k]
                for k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
                if kwargs.get(k) is not None
            }
            return self._embed_vision(encoder_cache, mm_hashes, vision_kw)
        raise ValueError(f"Qwen3-Omni: no encoder input in {sorted(kwargs)}")

    def _video_frame_runs(self, grid) -> list[tuple[int, int]]:
        """Frame ranges [f0, f1) of one video [t, h, w] that each fit one vision graph."""
        from vllm_neuron.model.qwen3_vl.utils.vision_block_packing import split_items_for_bucket

        nc = self.config.vision_config.neuron_config
        t, h, w = (int(v) for v in grid)
        runs = split_items_for_bucket(
            [[h * w]] * t,
            nc.get_attention_block_sizes(),
            nc.num_encoder_input_buckets,
            dp_size=nc.dp_size,
            buckets_by_size=nc.get_buckets_by_block_size(),
        )
        return [(r[0], r[-1] + 1) for r in runs]

    def _embed_vision(self, encoder_cache, mm_hashes, kw):
        """Vision encode; a video larger than the largest vision graph is encoded in frame runs.

        The vision tower attends within each frame ([1, h, w] grids, per-frame position
        embeddings), so splitting a video between frames gives the same embeddings. The
        video's encoder cache blocks are reserved once for the whole item; each run writes
        its frames' slice (``_SlicedCache``).
        """
        grids = kw.get("video_grid_thw")
        runs = [] if grids is None else [self._video_frame_runs(g) for g in grids.tolist()]
        if all(len(r) == 1 for r in runs):
            return Qwen3VLGenerationMixin.embed_multimodal(
                self, encoder_cache=encoder_cache, mm_hashes=mm_hashes, **kw
            )
        pv = kw["pixel_values_videos"]
        merge = self.get_vision_token_merge_factor(self.config)
        cbs = encoder_cache.block_size
        row = 0
        for i, (g, frame_runs) in enumerate(zip(grids.tolist(), runs)):
            t, h, w = g
            rows = t * h * w
            if len(frame_runs) == 1:
                Qwen3VLGenerationMixin.embed_multimodal(
                    self,
                    encoder_cache=encoder_cache,
                    mm_hashes=[mm_hashes[i]],
                    pixel_values_videos=pv[row : row + rows],
                    video_grid_thw=grids[i : i + 1],
                )
                row += rows
                continue
            per_frame = h * w // merge // cbs  # cache blocks of one frame
            blocks = encoder_cache.allocate(mm_hashes[i], [cbs] * (t * per_frame))
            for f0, f1 in frame_runs:
                Qwen3VLGenerationMixin.embed_multimodal(
                    self,
                    encoder_cache=_SlicedCache(
                        encoder_cache, blocks[f0 * per_frame : f1 * per_frame]
                    ),
                    mm_hashes=[mm_hashes[i]],
                    pixel_values_videos=pv[row + f0 * h * w : row + f1 * h * w],
                    video_grid_thw=torch.tensor([[f1 - f0, h, w]], dtype=grids.dtype),
                )
            logger.info(
                "Qwen3-Omni: video of %d frames (%d embeds) encoded in %d runs",
                t,
                t * h * w // merge,
                len(frame_runs),
            )
            row += rows
        return None

    def _audio_runs(self, feature_lens: list[int]) -> list[tuple[int, int]]:
        """Split a step's audio clips into runs [a, b) that each fit the largest audio bucket.

        The step budget is the vision tower's (``get_max_encoder_embed_budget``), so the
        clips of one step can need more blocks than one audio graph holds. Clips stay in
        order; a run grows while ``plan_audio_blocks`` still finds a bucket. One clip that
        fits no bucket raises (the request check rejects such a clip before scheduling).
        """
        from vllm_neuron.model.qwen3_asr.utils.audio_preprocessing import plan_audio_blocks

        ac = self.config.audio_config
        nc = ac.neuron_config

        def fits(lens):
            try:
                plan_audio_blocks(
                    lens,
                    block_size=nc.encoder_attention_block_size,
                    window_tokens=ac.window_tokens,
                    n_window=ac.n_window,
                    n_window_infer=ac.n_window_infer,
                    buckets=nc.num_encoder_input_buckets,
                    one_item_per_block=True,
                    dp_size=nc.dp_size,
                )
            except ValueError:
                return False
            return True

        if fits(feature_lens):
            return [(0, len(feature_lens))]
        runs, a = [], 0
        for b in range(1, len(feature_lens) + 1):
            if not fits(feature_lens[a:b]):
                if b - 1 == a:
                    raise ValueError(
                        f"Qwen3-Omni: an audio clip of {feature_lens[a]} mel frames does not fit "
                        f"the largest audio encoder bucket ({max(nc.num_encoder_input_buckets)} "
                        "blocks)"
                    )
                runs.append((a, b - 1))
                a = b - 1
        runs.append((a, len(feature_lens)))
        logger.info("Qwen3-Omni: %d audio clips encoded in %d runs", len(feature_lens), len(runs))
        return runs

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config) -> int:
        return _thinker_hf(hf_config).vision_config.spatial_merge_size ** 2

    @classmethod
    def get_max_pixels_token_count(cls, hf_config, max_pixels: int) -> int:
        return max_pixels // (_thinker_hf(hf_config).vision_config.patch_size ** 2)

    @classmethod
    def get_max_encoder_embed_budget(cls, hf_config, encoder_neuron_config):
        """Per-step encoder budget (embed tokens): the vision tower's (graph or encoder cache).

        The scheduler caps the encoder tokens of one step at this value, whatever their
        modality. A step of audio clips larger than the audio tower's largest bucket is
        encoded in several runs (``_audio_runs``), so the audio buckets bound only one clip;
        the platform's request check rejects a longer clip (``config.audio_embed_budget``).
        Without a vision tower the audio budget bounds the step.
        """
        if encoder_neuron_config is not None and encoder_neuron_config.num_encoder_input_buckets:
            # A video larger than the largest graph is encoded in frame runs (_embed_vision):
            # a step then takes up to the encoder cache (encoder_cache_num_blocks, minus the
            # scratch block).
            graph = max(encoder_neuron_config.num_encoder_input_buckets) // (
                cls.get_vision_token_merge_factor(hf_config)
            )
            cache_blocks = getattr(encoder_neuron_config, "encoder_cache_num_blocks", None) or 0
            return max(graph, cache_blocks - 1)
        try:
            audio_nc = audio_encoder_neuron_config()
        except Exception:  # noqa: BLE001 - no current vLLM config in this process
            audio_nc = None
        if audio_nc is not None and audio_nc.num_encoder_input_buckets:
            return audio_embed_budget(hf_config, audio_nc)
        return None

    @classmethod
    def get_encoder_cache_block_size(cls, hf_config, encoder_neuron_config):
        # One cache row per embed token: a video frame (merged H*W) and an audio clip
        # both fill whole blocks of 1.
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size not in (None, 1):
            raise ValueError(
                "Qwen3-Omni: encoder_cache_block_size must be 1 (shared by audio and vision)"
            )
        return 1

    @classmethod
    def get_encoder_cache_blocks_needed(cls, hf_config, encoder_neuron_config, encoder_cache_size):
        return encoder_cache_size

    @classmethod
    def get_placeholder_is_embed(cls, hf_config, modality, placeholder_token_ids):
        if modality != "video":
            return None
        video_token_id = _thinker_hf(hf_config).video_token_id
        return [tok == video_token_id for tok in placeholder_token_ids]

    # -- M-RoPE ---------------------------------------------------------------

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """Qwen3-Omni M-RoPE (vLLM-Omni's implementation, bound to a config shim).

        Text and audio: sequential positions on all three axes. Image: (t, h, w) grid with
        t scaled by ``position_id_per_seconds``. Video: t scaled by
        ``second_per_grid_ts * position_id_per_seconds``; with ``use_audio_in_video`` the
        video and audio tokens are interleaved by time between audio bos/eos.
        """
        return _omni_mrope(self.config)(input_tokens, mm_features)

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
        t0 = __import__("time").time()
        for layer in self.language_model.layers:
            layer.mlp.quantize_experts_fp8()
        logger.info(
            "Qwen3-Omni thinker: FP8 routed experts (%.1fs)", __import__("time").time() - t0
        )
        self.language_model.prepare_decode_megakernel()
        if _speech_enabled():  # the capture buffer only feeds the talker
            self.language_model.prepare_capture_buffer(device)
        if self.visual is not None:
            # thinker.visual.* (encoder TP group, CPU-side then moved by the runner)
            self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
        if self.audio_tower is not None:
            # thinker.audio_tower.* (encoder TP group, CPU-side then moved by the runner)
            self.audio_tower.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
            self._pad_audio_projection()

    def _pad_audio_projection(self) -> None:
        """Zero-pad the audio projector to the encoder cache row width.

        With a vision tower the cache rows hold [main | deepstack x 3]; the audio tower
        writes ``x.reshape(-1, row_width)``, so its output must be that wide. The extra
        columns are exactly 0: audio positions get no deepstack term (as in HF).
        """
        vc = self.config.vision_config
        if vc is None:
            return
        width = vc.out_hidden_size * (1 + len(vc.deepstack_visual_indexes or []))
        proj = self.audio_tower.proj2
        if proj.out_features == width:
            return
        padded = nn.Linear(proj.in_features, width, dtype=proj.weight.dtype)
        with torch.no_grad():
            padded.weight.zero_()
            padded.bias.zero_()
            padded.weight[: proj.out_features].copy_(proj.weight)
            padded.bias[: proj.out_features].copy_(proj.bias)
        self.audio_tower.proj2 = padded
