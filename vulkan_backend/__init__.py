"""AudioMuse-AI plugin for Vulkan acceleration via WebGPU EP and whisper.cpp.

Follows AudioMuse-AI's plugin contract (docs/PLUGIN.md):
- Import and ``register(ctx)`` stay fast: no database or network calls.
- Heavy asset downloads run inside ``ctx.on_install(run_install_bootstrap)``.
- Failures log clearly and never prevent AudioMuse-AI from starting.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from .bootstrap import (
    default_model_path,
    default_whisper_bin,
    run_install_bootstrap,
)
from .onnx_ep import (
    WEBGPU_EP_NAME,
    build_webgpu_session_options,
    ensure_webgpu_ep_registered,
    get_available_providers,
)
from .whisper_vulkan import WhisperCppVulkanASR

logger = logging.getLogger(__name__)

__all__ = [
    "WEBGPU_EP_NAME",
    "WhisperCppVulkanASR",
    "build_webgpu_session_options",
    "register",
]


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def register(ctx: Any) -> None:
    """Register install bootstrap, ONNX WebGPU (Vulkan) EP, and whisper.cpp ASR."""
    on_install = getattr(ctx, "on_install", None)
    if callable(on_install):
        on_install(run_install_bootstrap)

    enable_onnx = _env_flag("AUDIOMUSE_VULKAN_ONNX", default=True)
    enable_asr = _env_flag("AUDIOMUSE_VULKAN_WHISPER", default=True)

    if enable_onnx:
        _register_onnx(ctx)

    if enable_asr:
        _register_asr(ctx)


def _register_onnx(ctx: Any) -> None:
    register_onnx = getattr(ctx, "register_onnx_provider", None)
    if not callable(register_onnx):
        logger.warning(
            "AudioMuse-AI plugin context does not expose register_onnx_provider; "
            "skipping Vulkan/WebGPU ONNX registration."
        )
        return

    try:
        registered = ensure_webgpu_ep_registered()
        providers = get_available_providers()
        if WEBGPU_EP_NAME not in providers:
            logger.info(
                "ONNX provider %s not available (registered=%s, available=%s); "
                "falling back to default providers.",
                WEBGPU_EP_NAME,
                registered,
                providers,
            )
            return

        position = os.environ.get("AUDIOMUSE_VULKAN_EP_POSITION", "before_cpu")
        if position not in {"before_cpu", "before_cuda"}:
            position = "before_cpu"

        register_onnx(WEBGPU_EP_NAME, position=position)
        logger.info("Registered %s at position=%s.", WEBGPU_EP_NAME, position)
    except Exception:
        logger.exception("Failed to register %s; continuing with CPU fallback.", WEBGPU_EP_NAME)


def _register_asr(ctx: Any) -> None:
    register_analysis = getattr(ctx, "register_analysis_provider", None)
    if not callable(register_analysis):
        logger.warning(
            "AudioMuse-AI plugin context does not expose register_analysis_provider; "
            "skipping whisper.cpp Vulkan ASR registration."
        )
        return

    model_path = str(default_model_path())
    binary_path = default_whisper_bin()

    def _asr_factory(*args: Any, **kwargs: Any) -> WhisperCppVulkanASR:
        return WhisperCppVulkanASR(
            binary_path=binary_path,
            model_path=model_path,
            language=os.environ.get("AUDIOMUSE_WHISPER_LANGUAGE", "auto"),
            threads=int(os.environ.get("AUDIOMUSE_WHISPER_THREADS", "4")),
            timeout_seconds=int(os.environ.get("AUDIOMUSE_WHISPER_TIMEOUT", "600")),
            no_gpu=_env_flag("AUDIOMUSE_WHISPER_NO_GPU", default=False),
        )

    try:
        register_analysis("asr", _asr_factory)
        logger.info(
            "Registered whisper.cpp Vulkan ASR provider (bin=%s, model=%s).",
            binary_path,
            model_path,
        )
    except Exception:
        logger.exception("Failed to register whisper.cpp Vulkan ASR provider.")
