# SPDX-License-Identifier: Apache-2.0
"""Neuron configs for the Qwen3-Omni-30B-A3B thinker.

The HF checkpoint nests the thinker LM config at
``config.thinker_config.text_config``. The text decoder is Qwen3-VL's decoder
(GQA + QK-norm + interleaved M-RoPE) with the dense MLP swapped for a
Qwen3-MoE block, so the text config extends ``Qwen3VLTextConfig`` with the MoE
fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.model.qwen3_vl.config import (
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    _from_hf_sub_config,
)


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


def audio_encoder_neuron_config(vllm_config=None) -> EncoderNeuronConfig | None:
    """The audio tower's EncoderNeuronConfig, from ``additional_config.audio_encoder_neuron_config``.

    The vLLM Neuron runner drives one encoder through ``encoder_neuron_config``; for
    Qwen3-Omni that is the vision tower (its buckets count pre-merge patches). The audio
    tower has its own buckets (attention blocks) and its own TP/DP, so it gets its own
    config; ``serving.Qwen3OmniSpeechWorker`` compiles and warms it.
    """
    if vllm_config is None:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
    d = (getattr(vllm_config, "additional_config", None) or {}).get("audio_encoder_neuron_config")
    if not d:
        return None
    cfg = EncoderNeuronConfig.from_dict(dict(d))
    cfg.resolve_tp_dp(vllm_config.parallel_config.world_size)
    return cfg
