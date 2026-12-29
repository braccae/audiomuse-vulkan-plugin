"""ONNX Runtime WebGPU (Vulkan via Dawn) Execution Provider helpers.

Important runtime caveats on Linux (as of late 2026):
1. ``onnxruntime-ep-webgpu`` requires ``onnxruntime>=1.24.4`` and system
   ``libvulkan.so.1`` plus a Vulkan ICD (e.g. ``mesa-vulkan-drivers``).
2. Passing ``providers=["WebGpuExecutionProvider", "CPUExecutionProvider"]``
   by name alone can silently fall back to CPU with the plugin EP. Use
   ``build_webgpu_session_options()`` (``PREFER_GPU`` device policy) when
   creating sessions directly.
3. Concurrent ``InferenceSession.run()`` across multiple sessions on Linux
   Vulkan can trigger crashes (microsoft/onnxruntime#32561). Use
   ``SerializedVulkanRunner`` to serialize calls across sessions.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

WEBGPU_EP_NAME = "WebGpuExecutionProvider"
_REGISTER_LOCK = threading.Lock()
_REGISTERED = False


def get_available_providers() -> list[str]:
    """Return providers reported by ``onnxruntime.get_available_providers()``."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return []
    return list(ort.get_available_providers())


def ensure_webgpu_ep_registered() -> bool:
    """Register the ``onnxruntime-ep-webgpu`` plugin EP library if installed.

    Returns True if registration succeeded (or was already done), False if the
    runtime or plugin EP package is absent.
    """
    global _REGISTERED
    if _REGISTERED:
        return True

    with _REGISTER_LOCK:
        if _REGISTERED:
            return True

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("onnxruntime is not installed.")
            return False

        # Standalone onnxruntime-webgpu wheels already expose the EP natively.
        if WEBGPU_EP_NAME in ort.get_available_providers():
            _REGISTERED = True
            return True

        try:
            import onnxruntime_ep_webgpu  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("onnxruntime-ep-webgpu package is not installed.")
            return False

        register_fn = getattr(ort, "register_execution_provider_library", None)
        get_lib_path = getattr(onnxruntime_ep_webgpu, "get_library_path", None)
        get_ep_name = getattr(onnxruntime_ep_webgpu, "get_ep_name", None)
        if not callable(register_fn) or not callable(get_lib_path):
            logger.warning(
                "Installed onnxruntime or onnxruntime-ep-webgpu does not expose "
                "plugin EP registration helpers."
            )
            return False

        ep_name = get_ep_name() if callable(get_ep_name) else WEBGPU_EP_NAME
        lib_path = get_lib_path()
        register_fn(ep_name, lib_path)
        _REGISTERED = True
        logger.info("Registered ONNX plugin EP %s from %s.", ep_name, lib_path)
        return True


def build_webgpu_session_options(
    prefer_gpu: bool = True,
    graph_optimization_level: Any | None = None,
) -> Any:
    """Create ``ort.SessionOptions`` configured for the WebGPU/Vulkan plugin EP.

    Setting ``OrtExecutionProviderDevicePolicy.PREFER_GPU`` avoids the silent
    CPU fallback seen when selecting ``WebGpuExecutionProvider`` by name alone.
    """
    import onnxruntime as ort  # type: ignore[import-not-found]

    opts = ort.SessionOptions()
    if graph_optimization_level is not None:
        opts.graph_optimization_level = graph_optimization_level

    if prefer_gpu:
        policy_enum = getattr(ort, "OrtExecutionProviderDevicePolicy", None)
        set_policy = getattr(opts, "set_provider_selection_policy", None)
        if policy_enum is not None and callable(set_policy):
            set_policy(policy_enum.PREFER_GPU)
        else:
            logger.warning(
                "onnxruntime does not expose OrtExecutionProviderDevicePolicy.PREFER_GPU; "
                "session may fall back to CPU."
            )

    return opts


class SerializedVulkanRunner:
    """Process-wide mutex wrapper around ``InferenceSession.run()``.

    Works around concurrent multi-session Vulkan crashes
    (microsoft/onnxruntime#32561).
    """

    _global_lock = threading.Lock()

    def __init__(self, session: Any) -> None:
        self._session = session

    def run(self, output_names: list[str] | None, input_feed: dict[str, Any], **kwargs: Any) -> Any:
        with self._global_lock:
            return self._session.run(output_names, input_feed, **kwargs)
