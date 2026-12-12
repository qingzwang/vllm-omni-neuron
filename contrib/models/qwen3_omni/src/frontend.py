# SPDX-License-Identifier: Apache-2.0
"""Frontend glue for the single-stage Qwen3-Omni Neuron pipeline.

vLLM-Omni's chat endpoint routes every ``OmniRequestOutput`` by its
``final_output_type``, which is one value per stage. Our one stage produces
text tokens and audio chunks, so ``AsyncOmni.generate`` is wrapped to:

* tell the engine whether this request wants speech and which speaker
  (``SamplingParams.extra_args``: ``speech`` / ``speaker``), and
* split each output carrying audio into a text output and an audio output.

``AsyncOmniBase.__init__`` is wrapped to advertise ``["text", "audio"]`` as the
output modalities of the pipeline. Nothing changes for other pipelines.
"""

from __future__ import annotations

import copy
import functools
import importlib.abc
import importlib.util
import logging
import sys

logger = logging.getLogger(__name__)

_installed = False
# model_stage of the plugin's ``qwen3_omni_moe_neuron`` topology
# (vllm_omni_neuron/diffusion/pipeline_topologies.py)
STAGE_NAME = "thinker_speech_neuron"


def _is_ours(engine) -> bool:
    try:
        metas = [engine.get_stage_metadata(i) for i in range(engine.num_stages)]
    except Exception:  # noqa: BLE001
        return False
    return len(metas) == 1 and getattr(metas[0], "model_stage", None) == STAGE_NAME


def _split(out):
    """-> [text_out, audio_out] (either may be dropped) for one OmniRequestOutput."""
    co = out.outputs[0] if out.outputs else None
    mm = getattr(co, "multimodal_output", None) if co is not None else None
    audio = (mm or {}).get("audio") if hasattr(mm, "get") else None
    if audio is None or (isinstance(audio, list) and not audio):
        if co is None or co.finish_reason is None:
            return [out]
        # last output without a final waveform: still close the audio modality
        a = copy.copy(out)
        ac = copy.copy(co)
        ac.text, ac.token_ids, ac.multimodal_output = "", [], None
        a.outputs = [ac] + list(out.outputs[1:])
        a.final_output_type = "audio"
        return [out, a]
    res = []
    has_text = bool(co.text) or bool(co.token_ids) or co.finish_reason is not None
    if has_text:
        t = copy.copy(out)
        tc = copy.copy(co)
        tc.multimodal_output = None
        t.outputs = [tc] + list(out.outputs[1:])
        t.final_output_type = "text"
        res.append(t)
    a = copy.copy(out)
    ac = copy.copy(co)
    ac.text, ac.token_ids = "", []
    a.outputs = [ac] + list(out.outputs[1:])
    a.final_output_type = "audio"
    res.append(a)
    return res


def install() -> None:
    global _installed
    if _installed:
        return
    try:
        from vllm_omni.entrypoints.async_omni import AsyncOmni
        from vllm_omni.entrypoints.async_omni_base import AsyncOmniBase
    except Exception:  # noqa: BLE001 - vLLM-Omni frontend not available
        return

    orig_init = AsyncOmniBase.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if _is_ours(self.engine):
            self._q3o_neuron = True
            mods = [m for m in (self.output_modalities or []) if m]
            self.output_modalities = list(dict.fromkeys(mods + ["text", "audio"]))

    AsyncOmniBase.__init__ = __init__

    orig_generate = AsyncOmni.generate

    @functools.wraps(orig_generate)
    async def generate(
        self,
        prompt,
        request_id="",
        *args,
        sampling_params_list=None,
        output_modalities=None,
        **kwargs,
    ):
        if not getattr(self, "_q3o_neuron", False):
            async for o in orig_generate(
                self,
                prompt,
                request_id,
                *args,
                sampling_params_list=sampling_params_list,
                output_modalities=output_modalities,
                **kwargs,
            ):
                yield o
            return
        want_audio = output_modalities is None or "audio" in output_modalities
        if sampling_params_list is None:
            sampling_params_list = [copy.deepcopy(p) for p in self.default_sampling_params_list]
        sp = sampling_params_list[0] = copy.copy(sampling_params_list[0])
        xa = dict(getattr(sp, "extra_args", None) or {})
        xa["speech"] = bool(want_audio)
        info = prompt.get("additional_information") if isinstance(prompt, dict) else None
        spk = (info or {}).get("speaker")
        if spk:
            xa["speaker"] = spk[0] if isinstance(spk, list) else spk
        sp.extra_args = xa
        async for o in orig_generate(
            self,
            prompt,
            request_id,
            *args,
            sampling_params_list=sampling_params_list,
            output_modalities=output_modalities,
            **kwargs,
        ):
            for part in _split(o) if want_audio else [o]:
                yield part

    AsyncOmni.generate = generate
    _installed = True
    logger.info("Qwen3-Omni Neuron frontend patch installed (text + audio output)")


_MODULE = "vllm_omni.entrypoints.async_omni"


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """One-shot finder: run ``install`` right after ``vllm_omni.entrypoints.async_omni`` loads.

    Importing it from platform activation would be circular (activation runs
    inside ``import vllm_omni``), and the general-plugins hook runs too late in
    the API server process, after ``AsyncOmni`` exists.
    """

    def find_spec(self, fullname, path, target=None):
        if fullname != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_then_install(module):
            exec_module(module)
            try:
                install()
            except Exception:  # noqa: BLE001 - never break the import itself
                logger.warning("Qwen3-Omni Neuron frontend patch failed", exc_info=True)

        spec.loader.exec_module = exec_then_install
        return spec


def install_when_imported() -> None:
    """Patch now if the frontend module is loaded, else as soon as it is."""
    module = sys.modules.get(_MODULE)
    if module is not None and not getattr(module.__spec__, "_initializing", False):
        install()
    elif not any(isinstance(f, _InstallAfterImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _InstallAfterImport())
