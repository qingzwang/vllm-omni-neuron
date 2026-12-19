# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni-30B-A3B on vLLM-Omni Neuron (contrib model).

Thinker, talker, code predictor and code2wav run co-located on the same Neuron workers
as one vLLM-Omni stage (the plugin's ``qwen3_omni_moe_neuron`` topology). Installing this
package registers, through plugin entry points that run in every process:

* the thinker model with the vLLM Neuron runner (``registry.py``), and
* the frontend glue that streams text and audio from the single stage (``frontend.py``),
* the ``pyav`` video loader (``video_loader.py``), and
* a wrapper of the Neuron platform's config check, so the encoder budget it computes
  includes the audio tower's buckets (``config.pin_config_for_platform_checks``), and
* a cleanup of the frontend multimodal cache when a request is rejected after
  processing, and blake3 item hashing on 8 threads (``mm_cache.py``).
"""


def register() -> None:
    """``vllm_omni.general_plugins`` and ``vllm.general_plugins`` entry point."""
    from qwen3_omni_neuron.config import pin_config_for_platform_checks
    from qwen3_omni_neuron.frontend import install_when_imported
    from qwen3_omni_neuron.mm_cache import drop_frontend_mm_cache_on_reject, threaded_mm_hasher
    from qwen3_omni_neuron.registry import register_neuron_models

    register_neuron_models()
    install_when_imported()
    pin_config_for_platform_checks()
    drop_frontend_mm_cache_on_reject()
    threaded_mm_hasher()
    try:
        from qwen3_omni_neuron.video_loader import register as register_video_loader

        register_video_loader()
    except ImportError:  # vLLM without the video loader registry
        pass
