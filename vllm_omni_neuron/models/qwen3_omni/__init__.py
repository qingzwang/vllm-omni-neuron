# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni-30B-A3B on Neuron (thinker, talker, code predictor, code2wav)."""

# Architecture names this package serves on the Neuron (vllm_neuron) runner.
NEURON_MODEL_REGISTRY = [
    (
        "Qwen3OmniMoeForConditionalGeneration",
        "vllm_omni_neuron.models.qwen3_omni.thinker:NeuronQwen3OmniThinkerForCausalLM",
    ),
]
