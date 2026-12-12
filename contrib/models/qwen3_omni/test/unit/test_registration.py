# SPDX-License-Identifier: Apache-2.0
"""CPU checks that the package's entry points register the Qwen3-Omni model, and that the
plugin provides the pipeline topology the deploy config selects."""

import pytest

pytest.importorskip("vllm_omni.config.pipeline_registry", reason="vllm_omni not installed")
pytest.importorskip("vllm_neuron.model.registry", reason="vllm_neuron not installed")


def test_entry_points_are_installed():
    from importlib.metadata import entry_points

    for group in ("vllm_omni.general_plugins", "vllm.general_plugins"):
        names = {ep.name: ep.value for ep in entry_points(group=group)}
        assert names.get("qwen3_omni_neuron") == "qwen3_omni_neuron:register", group


def test_register_adds_model():
    import qwen3_omni_neuron
    from vllm_neuron.model import registry

    qwen3_omni_neuron.register()
    models = dict(registry.get_models())
    assert models["Qwen3OmniMoeForConditionalGeneration"].__name__ == (
        "NeuronQwen3OmniThinkerForCausalLM"
    )


def test_plugin_topology_matches_the_package():
    from qwen3_omni_neuron.frontend import STAGE_NAME
    from qwen3_omni_neuron.serving import Qwen3OmniSpeechScheduler

    from vllm_omni_neuron.diffusion.pipeline_topologies import QWEN3_OMNI_NEURON_PIPELINE

    stage = QWEN3_OMNI_NEURON_PIPELINE.stages[0]
    assert stage.model_stage == STAGE_NAME
    assert stage.scheduler_cls == (
        f"{Qwen3OmniSpeechScheduler.__module__}.{Qwen3OmniSpeechScheduler.__name__}"
    )
