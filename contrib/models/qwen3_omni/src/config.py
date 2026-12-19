# SPDX-License-Identifier: Apache-2.0
"""Neuron configs for the Qwen3-Omni-30B-A3B thinker.

The HF checkpoint nests the thinker LM config at
``config.thinker_config.text_config``. The text decoder is Qwen3-VL's decoder
(GQA + QK-norm + interleaved M-RoPE) with the dense MLP swapped for a
Qwen3-MoE block, so the text config extends ``Qwen3VLTextConfig`` with the MoE
fields.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.model.qwen3_vl.config import (
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    _from_hf_sub_config,
)

logger = logging.getLogger(__name__)


@dataclass
class Qwen3OmniThinkerTextConfig(Qwen3VLTextConfig):
    """Thinker text decoder (Qwen3-MoE) config."""

    hidden_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    vocab_size: int = 152064
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 768
    norm_topk_prob: bool = True
    mlp_only_layers: list = field(default_factory=list)
    decoder_sparse_step: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.mlp_only_layers or self.decoder_sparse_step != 1:
            raise NotImplementedError(
                "Qwen3-Omni thinker on Neuron supports all-MoE layers only "
                f"(mlp_only_layers={self.mlp_only_layers}, "
                f"decoder_sparse_step={self.decoder_sparse_step})."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        cfg = _from_hf_sub_config(cls, hf_text_config, neuron_config)
        # transformers 5 exposes rope_parameters (incl. rope_theta); older
        # configs carry rope_scaling + rope_theta separately.
        rp = getattr(hf_text_config, "rope_parameters", None)
        if rp is None:
            rp = dict(getattr(hf_text_config, "rope_scaling", None) or {})
            rp["rope_theta"] = getattr(hf_text_config, "rope_theta", 1e6)
        cfg.rope_parameters = dict(rp)
        if cfg.torch_dtype is None:
            cfg.torch_dtype = torch.bfloat16
        return cfg


@dataclass
class Qwen3OmniThinkerConfig:
    """Top-level thinker config (text decoder + multimodal token ids)."""

    text_config: Qwen3OmniThinkerTextConfig | None = None
    # Vision encoder: Qwen3-VL's vision tower (same architecture), driven by the runner's
    # ``encoder_neuron_config``. Audio encoder: Qwen3-ASR's encoder architecture (Omni
    # sizes: d_model 1280, 32 layers, 20 heads), driven by
    # ``additional_config.audio_encoder_neuron_config``; see ``audio_encoder_neuron_config``.
    vision_config: Qwen3VLVisionConfig | None = None
    audio_config: object | None = None

    image_token_id: int = 151655
    video_token_id: int = 151656
    audio_token_id: int = 151675
    vision_start_token_id: int = 151652
    audio_start_token_id: int = 151669
    audio_end_token_id: int = 151670
    position_id_per_seconds: int = 13
    tie_word_embeddings: bool = False
    # Talker consumes thinker hidden states at this layer (0 = embeddings).
    accept_hidden_layer: int = 24

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "Qwen3OmniThinkerConfig":
        thinker = getattr(hf_config, "thinker_config", hf_config)
        text = Qwen3OmniThinkerTextConfig.from_hf_config(thinker.text_config, text_neuron_config)
        text.tie_word_embeddings = bool(getattr(thinker.text_config, "tie_word_embeddings", False))
        talker = getattr(hf_config, "talker_config", None)
        vision = audio = None
        if (
            encoder_neuron_config is not None
            and getattr(thinker, "vision_config", None) is not None
        ):
            vision = Qwen3VLVisionConfig.from_hf_config(
                thinker.vision_config, encoder_neuron_config
            )
        audio_nc = audio_encoder_neuron_config()
        if audio_nc is not None and getattr(thinker, "audio_config", None) is not None:
            from vllm_neuron.model.qwen3_asr.config import Qwen3ASRAudioConfig

            audio = Qwen3ASRAudioConfig.from_hf_config(thinker.audio_config, audio_nc)
        return cls(
            text_config=text,
            vision_config=vision,
            audio_config=audio,
            image_token_id=getattr(thinker, "image_token_id", 151655),
            video_token_id=getattr(thinker, "video_token_id", 151656),
            audio_token_id=getattr(thinker, "audio_token_id", 151675),
            vision_start_token_id=getattr(thinker, "vision_start_token_id", 151652),
            audio_start_token_id=getattr(thinker, "audio_start_token_id", 151669),
            audio_end_token_id=getattr(thinker, "audio_end_token_id", 151670),
            position_id_per_seconds=getattr(thinker, "position_id_per_seconds", 13),
            tie_word_embeddings=text.tie_word_embeddings,
            accept_hidden_layer=getattr(talker, "accept_hidden_layer", 24)
            if talker is not None
            else 24,
        )


_PINNED_VLLM_CONFIGS: list = []


@contextlib.contextmanager
def pinned_vllm_config(vllm_config):
    """Make ``audio_encoder_neuron_config()`` read ``vllm_config`` inside the block.

    The encoder budget (``get_max_encoder_embed_budget``) is computed where vLLM has no
    current config: the Neuron platform's ``check_and_update_config`` (request validation)
    and the scheduler's constructor (per-step encoder cap). Without it the audio budget
    would be dropped and only the vision buckets would bound a step.
    """
    _PINNED_VLLM_CONFIGS.append(vllm_config)
    try:
        yield
    finally:
        _PINNED_VLLM_CONFIGS.pop()


def pin_config_for_platform_checks() -> None:
    """Patch the Neuron platform for Qwen3-Omni's second (audio) encoder.

    ``check_and_update_config`` runs under ``pinned_vllm_config`` and records the longest
    audio clip the audio tower takes (``audio_embed_budget``); ``validate_request`` rejects
    a longer clip with a 400. The generic per-item check uses the step budget, which is
    the vision tower's.
    """
    try:
        from vllm_neuron.vllm.platform import NeuronPlatform
    except ImportError:
        return
    orig = NeuronPlatform.check_and_update_config
    if getattr(orig, "_q3o_pinned", False):
        return
    orig_check = orig.__func__
    orig_validate = NeuronPlatform.validate_request.__func__

    def check_and_update_config(cls, vllm_config):
        with pinned_vllm_config(vllm_config):
            out = orig_check(cls, vllm_config)
        cls._q3o_encoder_cache_size = getattr(
            getattr(vllm_config, "scheduler_config", None), "encoder_cache_size", None
        )
        cls._q3o_audio_item_limit = None
        try:
            nc = audio_encoder_neuron_config(vllm_config)
            if nc is not None and nc.num_encoder_input_buckets:
                hf = vllm_config.model_config.hf_config
                cls._q3o_audio_item_limit = audio_embed_budget(hf, nc)
        except Exception as e:  # noqa: BLE001 - not a Qwen3-Omni config
            logger.debug("Qwen3-Omni audio clip limit not set: %s", e)
        return out

    def validate_request(cls, processed_inputs, params):
        placeholders = processed_inputs.get("mm_placeholders") or {}
        _check_overlapping_items(placeholders, getattr(cls, "_q3o_encoder_cache_size", None))
        limit = getattr(cls, "_q3o_audio_item_limit", None)
        for mm_pos in (placeholders.get("audio") or ()) if limit else ():
            n = mm_pos.get_num_embeds()
            if n > limit:
                raise ValueError(
                    f"One audio item in this request produces {n} embedding tokens. This value "
                    f"is more than the maximum that the compiled audio encoder supports "
                    f"({limit}). Send a shorter audio clip, or add a larger bucket to "
                    "num_encoder_input_buckets in audio_encoder_neuron_config."
                )
        return orig_validate(cls, processed_inputs, params)

    orig_fit = NeuronPlatform._validate_vision_bucket_fit.__func__

    def _validate_vision_bucket_fit(cls, vision_items):
        # A video is encoded in frame runs when it exceeds the largest vision graph
        # (thinker._embed_vision), so only its largest frame must fit one graph.
        items = [
            (off, m, [max(frames)] if m == "video" and frames else frames)
            for off, m, frames in vision_items
        ]
        return orig_fit(cls, items)

    check_and_update_config._q3o_pinned = True
    NeuronPlatform.check_and_update_config = classmethod(check_and_update_config)
    NeuronPlatform.validate_request = classmethod(validate_request)
    NeuronPlatform._validate_vision_bucket_fit = classmethod(_validate_vision_bucket_fit)


def _check_overlapping_items(placeholders, cache_size) -> None:
    """Reject a request whose overlapping multimodal items exceed the encoder cache.

    With ``use_audio_in_video`` the audio and video placeholders interleave (2 s chunks),
    so both items must sit in the encoder cache for any prefill chunk to start. The
    scheduler cannot place a request whose overlapping items need more than the cache
    holds; it waits forever. Items that do not overlap are encoded one after another.
    """
    if not cache_size:
        return
    items = sorted(
        (p.offset, p.offset + p.length, p.get_num_embeds(), modality)
        for modality, ps in placeholders.items()
        for p in ps or ()
    )
    end, total, group = -1, 0, []
    for start, stop, n, modality in items + [(float("inf"), 0, 0, None)]:
        if start >= end:
            if len(group) > 1 and total > cache_size:
                raise ValueError(
                    f"The overlapping {' and '.join(group)} items of this request need "
                    f"{total} encoder cache tokens, but the encoder cache holds "
                    f"{cache_size}. Send a shorter video, turn off use_audio_in_video, or "
                    "raise encoder_cache_num_blocks in encoder_neuron_config."
                )
            end, total, group = stop, 0, []
        end = max(end, stop)
        total += n
        group.append(modality)


def audio_embed_budget(hf_config, audio_nc) -> int:
    """Audio tokens one audio encoder run may carry: (largest bucket - reserve) blocks.

    The encoder packs each clip into its own blocks (a segment never crosses a block), so
    every clip can waste up to one block. Reserving one block per clip that can share a
    run keeps any admitted mix inside the largest bucket. It is also the longest clip a
    request may carry (``pin_config_for_platform_checks``).
    """
    from vllm_neuron.model.qwen3_asr.utils.audio_preprocessing import (
        get_max_real_tokens_per_block,
    )

    per_block = get_max_real_tokens_per_block(hf_config, audio_nc.encoder_attention_block_size)
    reserve = 4
    max_blocks = max(audio_nc.num_encoder_input_buckets)
    if max_blocks <= reserve:
        logger.warning(
            "Qwen3-Omni: largest audio encoder bucket (%d blocks) <= %d clips per run; "
            "long clips can overflow it. Add a bucket of >= %d blocks.",
            max_blocks,
            reserve,
            2 * reserve,
        )
        return max_blocks * per_block
    return (max_blocks - reserve) * per_block


def audio_encoder_neuron_config(vllm_config=None) -> EncoderNeuronConfig | None:
    """The audio tower's EncoderNeuronConfig, from ``additional_config.audio_encoder_neuron_config``.

    The vLLM Neuron runner drives one encoder through ``encoder_neuron_config``; for
    Qwen3-Omni that is the vision tower (its buckets count pre-merge patches). The audio
    tower has its own buckets (attention blocks) and its own TP/DP, so it gets its own
    config; ``serving.Qwen3OmniSpeechWorker`` compiles and warms it. Without an argument:
    the pinned config (``pinned_vllm_config``), else vLLM's current one.
    """
    if vllm_config is None and _PINNED_VLLM_CONFIGS:
        vllm_config = _PINNED_VLLM_CONFIGS[-1]
    if vllm_config is None:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
    d = (getattr(vllm_config, "additional_config", None) or {}).get("audio_encoder_neuron_config")
    if not d:
        return None
    cfg = EncoderNeuronConfig.from_dict(dict(d))
    cfg.resolve_tp_dp(vllm_config.parallel_config.world_size)
    return cfg
