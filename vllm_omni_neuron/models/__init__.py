# SPDX-License-Identifier: Apache-2.0
"""Autoregressive (LLM-stage) models served on the vLLM Neuron runner.

``vllm_neuron``'s ``NeuronWorker`` registers ``vllm_neuron.model.registry
.get_models()`` into vLLM's ``ModelRegistry`` in every worker process, after
vLLM's own registrations (it overrides upstream implementations on purpose).
We extend that list instead of registering directly, so our entries win the
same way and land in every worker, whichever engine (vLLM or vLLM-Omni)
spawned it.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

_PACKAGES = ("qwen3_omni",)
_patched = False


def _load(path: str):
    mod, _, attr = path.partition(":")
    return getattr(importlib.import_module(mod), attr)


def neuron_model_entries() -> list[tuple[str, type]]:
    entries = []
    for pkg in _PACKAGES:
        module = importlib.import_module(f"{__name__}.{pkg}")
        for arch, path in getattr(module, "NEURON_MODEL_REGISTRY", []):
            entries.append((arch, _load(path)))
    return entries


def register_neuron_models() -> None:
    """Append this plugin's models to vllm_neuron's model registry (idempotent)."""
    global _patched
    if _patched:
        return
    from vllm_neuron.model import registry

    original = registry.get_models

    def get_models():
        models = list(original())
        archs = {}
        for arch, cls in neuron_model_entries():
            archs[arch] = cls
        models = [(a, c) for a, c in models if a not in archs] + list(archs.items())
        return models

    registry.get_models = get_models
    _patched = True
    # Worker-side RPC entry points for co-located extra stages (Qwen3-Omni speech).
    from vllm_omni_neuron.models.qwen3_omni.speech import install_worker_methods

    install_worker_methods()
    logger.debug("Registered Neuron AR models: %s", [a for a, _ in neuron_model_entries()])
