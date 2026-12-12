# SPDX-License-Identifier: Apache-2.0
"""Single-stage Qwen3-Omni topology for Neuron: thinker + co-located speech.

vLLM-Omni's stock topology runs thinker, talker and code2wav as three stages
in separate processes; a NeuronCore belongs to one process, so on one chip the
speech models live inside the thinker's workers instead (``serving.py``). The
stage is declared ``final_output_type="text"``; the frontend patch in
``frontend.py`` splits each output carrying audio into a text and an audio
``OmniRequestOutput`` so the chat endpoint streams both.

Select it with ``pipeline: qwen3_omni_moe_neuron`` in the deploy yaml
(``examples/qwen3_omni/qwen3_omni_neuron.yaml``).
"""

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

STAGE_NAME = "thinker_speech_neuron"

QWEN3_OMNI_NEURON_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe_neuron",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    endpoint_restrictions=(
        EndpointRestriction(
            OmniServingCapability.COMPLETIONS,
            "Qwen3-Omni requires chat template structure for thinker-talker handoff. Use /v1/chat/completions instead.",
        ),
    ),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage=STAGE_NAME,
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={"detokenize": True},
            scheduler_cls="vllm_omni_neuron.models.qwen3_omni.serving.Qwen3OmniSpeechScheduler",
            # The talker state is not in the token stream: a replay cannot rebuild it.
            recompute_preemption="fail",
        ),
    ),
)
