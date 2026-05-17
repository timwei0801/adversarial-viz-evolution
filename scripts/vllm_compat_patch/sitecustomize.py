"""vLLM 0.15.1 + transformers 5.x compatibility patch for Qwen2.5-VL models.

This module is auto-loaded by Python via PYTHONPATH injection (sitecustomize.py
is a special module that Python imports at startup in every process).

Background (ADR: docs/decisions/2026-04-10-issue49-vllm-vl-compat.md):
    transformers 5.x removed slow image processors and changed
    Qwen2VLImageProcessorFast so that max_pixels/min_pixels are stored as
    None on instances (real values moved to size dict). vLLM 0.15.1 reads
    image_processor.max_pixels directly during init, gets None, and crashes
    with TypeError in smart_resize().

    Additionally, transformers 5.x's Qwen2_5_VLTextConfig dropped the
    tie_word_embeddings attribute that vLLM 0.15.1's qwen2.py expects.

Patches applied:
    1. Qwen2VLImageProcessorFast.max_pixels = 12845056  (14*14*4*1280)
       Qwen2VLImageProcessorFast.min_pixels = 3136       (56*56)
    2. Qwen2_5_VLTextConfig.tie_word_embeddings = False

Why sitecustomize and not monkey-patch in the main process?
    vLLM uses multiprocessing.spawn for EngineCore workers. Spawned
    processes re-import all modules from scratch, so any monkey-patch
    applied in the parent process is lost. sitecustomize.py, loaded via
    PYTHONPATH, is executed by every Python process at startup, including
    spawned children.

When to remove this patch:
    - When vLLM is upgraded to a version that handles transformers 5.x
      Qwen2VLImageProcessorFast natively (check if the TypeError in
      smart_resize is fixed without this patch).
    - OR when transformers is downgraded to 4.x (where the slow processor
      still has max_pixels as a real attribute).

Verified on:
    vLLM 0.15.1, transformers 5.2.0, Qwen2.5-VL-7B-Instruct
    GPU: NVIDIA RTX A6000 49GB
    Date: 2026-04-10
"""

import sys


def _patch_image_processor() -> None:
    """Restore max_pixels/min_pixels as class attributes on the fast processor."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    Qwen2VLImageProcessorFast.max_pixels = 12845056  # 14*14*4*1280
    Qwen2VLImageProcessorFast.min_pixels = 3136  # 56*56
    print(
        "[sitecustomize] Patched Qwen2VLImageProcessorFast.max_pixels/min_pixels",
        file=sys.stderr,
        flush=True,
    )


def _patch_text_config() -> None:
    """Restore tie_word_embeddings on Qwen2_5_VLTextConfig.

    The top-level Qwen2_5_VLConfig sets it to False, so we mirror that.
    """
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLTextConfig,
    )

    Qwen2_5_VLTextConfig.tie_word_embeddings = False
    print(
        "[sitecustomize] Patched Qwen2_5_VLTextConfig.tie_word_embeddings=False",
        file=sys.stderr,
        flush=True,
    )


for _patch in (_patch_image_processor, _patch_text_config):
    try:
        _patch()
    except Exception as exc:  # noqa: BLE001
        # Never break Python startup for any reason — just log and continue.
        print(
            f"[sitecustomize] {_patch.__name__} skipped: {exc}",
            file=sys.stderr,
            flush=True,
        )
