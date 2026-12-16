# SPDX-License-Identifier: Apache-2.0
"""Serve the Qwen3-Omni thinker on the vLLM Neuron runner.

``vllm_neuron``'s ``NeuronWorker`` registers ``vllm_neuron.model.registry.get_models()``
into vLLM's ``ModelRegistry`` in every worker process, after vLLM's own registrations (it
overrides upstream implementations on purpose). This module extends that list instead of
registering directly, so the entry wins the same way and lands in every worker, whichever
engine (vLLM or vLLM-Omni) spawned it.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Architecture -> "module:class" served by this package.
NEURON_MODELS = {
    "Qwen3OmniMoeForConditionalGeneration": (
        "qwen3_omni_neuron.thinker:NeuronQwen3OmniThinkerForCausalLM"
    ),
}
_patched = False


def _load(path: str):
    import importlib

    mod, _, attr = path.partition(":")
    return getattr(importlib.import_module(mod), attr)


def register_neuron_models() -> None:
    """Append this package's models to vllm_neuron's model registry (idempotent)."""
    global _patched
    if _patched:
        return
    from vllm_neuron.model import registry

    original = registry.get_models

    def get_models():
        ours = {arch: _load(path) for arch, path in NEURON_MODELS.items()}
        return [(a, c) for a, c in original() if a not in ours] + list(ours.items())

    registry.get_models = get_models
    _expose_vision_config()
    _patched = True
    # Worker-side RPC entry points of the co-located speech stages.
    from qwen3_omni_neuron.speech import install_worker_methods

    install_worker_methods()
    logger.debug("Qwen3-Omni: registered Neuron models %s", list(NEURON_MODELS))


def _expose_vision_config() -> None:
    """Expose ``thinker_config.vision_config`` as ``hf_config.vision_config``.

    The vLLM Neuron platform and runner find a model's vision tower through the top-level
    ``hf_config.vision_config``: it turns on the vision bucket/packing config, and it sizes
    the encoder cache rows to ``out_hidden_size * (1 + len(deepstack_visual_indexes))``
    (main embedding + deepstack levels). Qwen3-Omni nests it under ``thinker_config``.
    """
    try:
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeConfig,
        )
    except ImportError:  # pragma: no cover - transformers without Qwen3-Omni
        return
    if "vision_config" in Qwen3OmniMoeConfig.__dict__:
        return

    def vision_config(self):
        thinker = getattr(self, "thinker_config", None)
        vc = getattr(thinker, "vision_config", None)
        if vc is None:
            raise AttributeError("vision_config")
        return vc

    Qwen3OmniMoeConfig.vision_config = property(vision_config)
