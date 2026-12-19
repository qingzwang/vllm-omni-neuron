# SPDX-License-Identifier: Apache-2.0
"""Keep the frontend multimodal cache in step with the engine when a request is rejected.

The frontend (P0) keeps a shadow of the engine's (P1) multimodal cache and sends only
the hash for an item it has seen before. It records an item while the multimodal
processor runs. When the request is then rejected before it reaches the engine, P0
holds an item that P1 never got. Every later request with the same media then fails
with "Multi-modal processor cache miss".

Two places reject a request after the items are recorded:

* the multimodal processor itself, after its cache step. For example, the
  ``use_audio_in_video`` audio count check in the Qwen3-Omni processor.
* ``InputProcessor.process_inputs``, which runs ``validate_request`` after
  processing (Qwen3-Omni audio clip limit and overlapping-item check, the vision
  bucket fit).

Both wrappers drop the request's entries when they re-raise. The next request then
sends the data again. Clearing the frontend cache is always safe: it only causes a
resend.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)


def drop_frontend_mm_cache_on_reject() -> None:
    try:
        from vllm.renderers.base import BaseRenderer
        from vllm.v1.engine.input_processor import InputProcessor
    except ImportError:
        return
    if getattr(BaseRenderer._process_multimodal, "_q3o_wrapped", False):
        return

    orig_mm = BaseRenderer._process_multimodal

    def _process_multimodal(self, *args, **kwargs):
        try:
            return orig_mm(self, *args, **kwargs)
        except Exception:
            # This runs on the renderer's multimodal executor, which serializes
            # cache access. The request's hashes are not known here, so clear the
            # whole frontend cache.
            self.clear_mm_cache()
            logger.info("Qwen3-Omni: multimodal processing failed; frontend mm cache cleared")
            raise

    orig_pi = InputProcessor.process_inputs

    def process_inputs(self, request_id, prompt, *args, **kwargs):
        try:
            return orig_pi(self, request_id, prompt, *args, **kwargs)
        except Exception:
            _invalidate(self, prompt)
            raise

    _process_multimodal._q3o_wrapped = True
    BaseRenderer._process_multimodal = _process_multimodal
    InputProcessor.process_inputs = process_inputs


def _invalidate(input_processor, prompt) -> None:
    hashes = []
    if isinstance(prompt, dict):
        for part in (prompt, prompt.get("encoder_prompt"), prompt.get("decoder_prompt")):
            if isinstance(part, dict):
                for hs in (part.get("mm_hashes") or {}).values():
                    hashes.extend(h for h in hs if isinstance(h, str))
    renderer = getattr(input_processor, "renderer", None)
    cache = getattr(renderer, "mm_processor_cache", None)
    if cache is None or not hashes:
        return
    for h in hashes:
        cache.invalidate(h)
    logger.info("Qwen3-Omni: request rejected; dropped %d frontend mm cache entries", len(hashes))


_HASH_THREADS = 8


def threaded_mm_hasher() -> None:
    """Hash multimodal items with blake3 on ``_HASH_THREADS`` threads.

    The item hash runs over the decoded data: ~330 MB of frames for a 120 s 720p video,
    ~70 ms on one thread, ~13 ms on eight. A blake3 digest does not depend on the
    thread count, so the cache keys stay the same.
    """
    import functools

    import vllm.multimodal.hasher as hasher

    orig = hasher._get_hasher_factory
    if getattr(orig, "_q3o_threaded", False):
        return

    @functools.lru_cache(maxsize=3)
    def _factory(algorithm):
        if algorithm == "blake3":
            from blake3 import blake3

            return functools.partial(blake3, max_threads=_HASH_THREADS)
        return orig(algorithm)

    _factory._q3o_threaded = True
    hasher._get_hasher_factory = _factory
