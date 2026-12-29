"""ONNX Runtime WebGPU (Vulkan via Dawn) Execution Provider helpers.

Important runtime caveats on Linux (as of late 2026):
1. ``onnxruntime-ep-webgpu`` requires ``onnxruntime>=1.24.4`` and system
   ``libvulkan.so.1`` plus a Vulkan ICD (e.g. ``mesa-vulkan-drivers``).
2. Passing ``providers=["WebGpuExecutionProvider", "CPUExecutionProvider"]``
   by string name alone silently drops the plugin EP on ORT 1.28+ and falls
   back to CPU. ``install_webgpu_session_hook()`` intercepts calls requesting
   ``WebGpuExecutionProvider`` and binds the ``OrtEpDevice`` via
   ``sess_options.add_provider_for_devices()`` (falling back to
   ``OrtExecutionProviderDevicePolicy.PREFER_GPU``).
3. AudioMuse-AI runs album jobs in forked worker children. Device enumeration
   (``ort.get_ep_devices()``) must stay lazy inside the worker child rather
   than running in the parent process prior to ``fork()``.
4. Concurrent ``InferenceSession.run()`` across multiple sessions on Linux
   Vulkan can trigger crashes (microsoft/onnxruntime#32561). WebGPU-backed
   sessions created through the hook automatically serialize ``.run()`` with
   ``SerializedVulkanRunner._global_lock``.
5. On ORT 1.28 with ``WebGpuExecutionProvider``, the layout transformer wraps
   2D ``BatchNormalization`` nodes with identity ``Transpose(perm=[0, 1])``
   nodes (e.g. in AudioMuse-AI's ``musicnn_prediction.onnx``). ORT's
   ``GemmTransposeFusion`` pass erroneously fuses that identity transpose into
   a downstream ``Gemm`` by setting ``transA=1``, causing
   ``INVALID_ARGUMENT: Inner dimensions of A and B must match`` at runtime.
   WebGPU sessions disable ``GemmTransposeFusion`` via
   ``optimization.disable_specified_optimizers`` while keeping all other
   graph optimizations enabled.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)

WEBGPU_EP_NAME = "WebGpuExecutionProvider"
CPU_EP_NAME = "CPUExecutionProvider"

_DISABLE_OPTIMIZERS_CONFIG_KEY = "optimization.disable_specified_optimizers"
_DEFAULT_DISABLED_WEBGPU_OPTIMIZERS: tuple[str, ...] = ("GemmTransposeFusion",)

_REGISTER_LOCK = threading.Lock()
_REGISTERED = False
_REGISTERED_PID: int | None = None

_HOOK_LOCK = threading.Lock()
_ORIGINAL_INFERENCE_SESSION: Any = None


def get_available_providers() -> list[str]:
    """Return providers reported by ``onnxruntime.get_available_providers()``."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return []
    return list(ort.get_available_providers())


def is_webgpu_ep_package_available() -> bool:
    """Return True if ``WebGpuExecutionProvider`` is native or plugin-installable."""
    if WEBGPU_EP_NAME in get_available_providers():
        return True
    try:
        import onnxruntime_ep_webgpu  # type: ignore[import-not-found]
    except ImportError:
        return False
    return callable(getattr(onnxruntime_ep_webgpu, "get_library_path", None))


def ensure_webgpu_ep_registered() -> bool:
    """Register the ``onnxruntime-ep-webgpu`` plugin EP library in this process.

    Fork-safe: tracks the PID where registration occurred so forked worker
    children re-verify registration in their own process without eagerly
    initializing Dawn/Vulkan devices in the parent process.
    """
    global _REGISTERED, _REGISTERED_PID
    pid = os.getpid()
    if _REGISTERED and _REGISTERED_PID == pid:
        return True

    with _REGISTER_LOCK:
        if _REGISTERED and _REGISTERED_PID == pid:
            return True

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("onnxruntime is not installed.")
            return False

        # Standalone onnxruntime-webgpu wheels already expose the EP natively.
        if WEBGPU_EP_NAME in ort.get_available_providers():
            _REGISTERED = True
            _REGISTERED_PID = pid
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
        try:
            register_fn(ep_name, lib_path)
        except Exception as exc:
            if "already registered" not in str(exc).lower():
                raise
            logger.debug("ONNX plugin EP %s was already registered in pid=%s.", ep_name, pid)

        _REGISTERED = True
        _REGISTERED_PID = pid
        logger.info("Registered ONNX plugin EP %s from %s (pid=%s).", ep_name, lib_path, pid)
        return True


def _apply_webgpu_session_workarounds(opts: Any) -> None:
    """Apply ORT SessionOptions workarounds required for WebGPU EP correctness.

    Disables ``GemmTransposeFusion`` via ``optimization.disable_specified_optimizers``
    (preserving any optimizers already disabled by the caller) to work around an
    ORT 1.28 bug where layout-inserted identity ``Transpose(perm=[0, 1])`` nodes
    are fused into ``Gemm`` with ``transA=1`` (breaking ``musicnn_prediction.onnx``).
    """
    add_entry = getattr(opts, "add_session_config_entry", None)
    if not callable(add_entry):
        return

    existing_raw = ""
    get_entry = getattr(opts, "get_session_config_entry", None)
    if callable(get_entry):
        try:
            existing_raw = str(get_entry(_DISABLE_OPTIMIZERS_CONFIG_KEY) or "")
        except Exception:
            # ORT raises RuntimeError when the config key has not been set yet.
            existing_raw = ""

    existing = [part.strip() for part in existing_raw.split(";") if part.strip()]
    merged = list(existing)
    added = False
    for optimizer_name in _DEFAULT_DISABLED_WEBGPU_OPTIMIZERS:
        if optimizer_name not in merged:
            merged.append(optimizer_name)
            added = True

    if added:
        add_entry(_DISABLE_OPTIMIZERS_CONFIG_KEY, ";".join(merged))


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

    _apply_webgpu_session_workarounds(opts)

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


def _extract_session_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Normalize positional and keyword args of ``ort.InferenceSession``."""
    rest = dict(kwargs)
    if args:
        path_or_bytes = args[0]
    else:
        path_or_bytes = rest.pop("path_or_bytes", None)

    sess_options = args[1] if len(args) > 1 else rest.pop("sess_options", None)
    providers = args[2] if len(args) > 2 else rest.pop("providers", None)
    provider_options = args[3] if len(args) > 3 else rest.pop("provider_options", None)
    return path_or_bytes, sess_options, providers, provider_options, rest


def _extract_webgpu_request(
    providers: Any,
    provider_options: Any,
) -> tuple[bool, dict[str, str]]:
    """Return ``(wants_webgpu, webgpu_options)`` from ``providers`` / ``provider_options``."""
    if not isinstance(providers, Sequence) or isinstance(providers, (str, bytes)):
        return False, {}

    webgpu_idx: int | None = None
    inline_opts: dict[str, Any] = {}
    for idx, entry in enumerate(providers):
        if entry == WEBGPU_EP_NAME:
            webgpu_idx = idx
            break
        if (
            isinstance(entry, tuple)
            and len(entry) >= 1
            and entry[0] == WEBGPU_EP_NAME
        ):
            webgpu_idx = idx
            if len(entry) > 1 and isinstance(entry[1], dict):
                inline_opts = dict(entry[1])
            break

    if webgpu_idx is None:
        return False, {}

    if not inline_opts and isinstance(provider_options, Sequence) and webgpu_idx < len(provider_options):
        candidate = provider_options[webgpu_idx]
        if isinstance(candidate, dict):
            inline_opts = dict(candidate)

    coerced = {str(k): str(v) for k, v in inline_opts.items()}
    return True, coerced


def _wrap_session_run(session: Any) -> Any:
    """Wrap ``session.run`` in-place with ``SerializedVulkanRunner._global_lock``."""
    orig_run = getattr(session, "run", None)
    if not callable(orig_run) or getattr(orig_run, "_audiomuse_vulkan_serialized", False):
        return session

    def _serialized_run(*args: Any, **kwargs: Any) -> Any:
        with SerializedVulkanRunner._global_lock:
            return orig_run(*args, **kwargs)

    _serialized_run._audiomuse_vulkan_serialized = True  # type: ignore[attr-defined]
    try:
        session.run = _serialized_run
    except (AttributeError, TypeError):
        return SerializedVulkanRunner(session)
    return session


def _create_webgpu_aware_session(
    ort: Any,
    orig_cls: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Intercept ``ort.InferenceSession`` when ``WebGpuExecutionProvider`` is requested."""
    path_or_bytes, sess_options, providers, provider_options, rest_kwargs = _extract_session_args(
        args, kwargs
    )
    wants_webgpu, webgpu_opts = _extract_webgpu_request(providers, provider_options)
    if not wants_webgpu:
        return orig_cls(*args, **kwargs)

    ensure_webgpu_ep_registered()

    get_ep_devices = getattr(ort, "get_ep_devices", None)
    webgpu_devs: list[Any] = []
    if callable(get_ep_devices):
        try:
            webgpu_devs = [
                dev
                for dev in get_ep_devices()
                if getattr(dev, "ep_name", None) == WEBGPU_EP_NAME
            ]
        except Exception:
            logger.exception("ort.get_ep_devices() failed; falling back to default ORT behavior.")
            webgpu_devs = []

    if not webgpu_devs:
        if sess_options is not None:
            _apply_webgpu_session_workarounds(sess_options)
            session = orig_cls(*args, **kwargs)
        elif WEBGPU_EP_NAME in get_available_providers():
            native_opts = ort.SessionOptions()
            _apply_webgpu_session_workarounds(native_opts)
            call_kwargs = dict(rest_kwargs)
            call_kwargs["sess_options"] = native_opts
            if providers is not None:
                call_kwargs["providers"] = providers
            if provider_options is not None:
                call_kwargs["provider_options"] = provider_options
            session = orig_cls(path_or_bytes, **call_kwargs)
        else:
            session = orig_cls(*args, **kwargs)
        active = list(session.get_providers()) if callable(getattr(session, "get_providers", None)) else []
        if WEBGPU_EP_NAME in active:
            session = _wrap_session_run(session)
        return session

    # Attach the plugin EP via SessionOptions and omit providers=/provider_options=
    # so ORT does not drop the device-attached plugin EP.
    opts = sess_options if sess_options is not None else ort.SessionOptions()
    _apply_webgpu_session_workarounds(opts)
    attached = False
    add_for_devices = getattr(opts, "add_provider_for_devices", None)
    if callable(add_for_devices):
        add_for_devices(webgpu_devs, webgpu_opts)
        attached = True
    else:
        policy_enum = getattr(ort, "OrtExecutionProviderDevicePolicy", None)
        set_policy = getattr(opts, "set_provider_selection_policy", None)
        if policy_enum is not None and callable(set_policy):
            set_policy(policy_enum.PREFER_GPU)
            attached = True

    if not attached:
        return orig_cls(*args, **kwargs)

    try:
        session = orig_cls(path_or_bytes, sess_options=opts, **rest_kwargs)
    except Exception:
        logger.warning(
            "WebGPU ONNX session creation failed for %s; falling back to %s.",
            path_or_bytes if isinstance(path_or_bytes, (str, os.PathLike)) else "<bytes>",
            CPU_EP_NAME,
            exc_info=True,
        )
        fallback_opts = ort.SessionOptions()
        return orig_cls(
            path_or_bytes,
            sess_options=fallback_opts,
            providers=[CPU_EP_NAME],
            **rest_kwargs,
        )

    active = list(session.get_providers()) if callable(getattr(session, "get_providers", None)) else []
    if WEBGPU_EP_NAME in active:
        session = _wrap_session_run(session)
        logger.debug("Created WebGPU-backed ONNX session (providers=%s).", active)
    else:
        logger.warning(
            "WebGPU EP device was attached but active providers are %s.",
            active,
        )
    return session


def install_webgpu_session_hook() -> bool:
    """Idempotently wrap ``onnxruntime.InferenceSession`` for plugin-EP binding.

    Returns True if the hook is installed (or already installed), False if
    ``onnxruntime`` is not importable.
    """
    global _ORIGINAL_INFERENCE_SESSION
    with _HOOK_LOCK:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("onnxruntime is not installed; skipping WebGPU session hook.")
            return False

        current = getattr(ort, "InferenceSession", None)
        if current is None:
            return False
        if getattr(current, "_audiomuse_webgpu_hooked", False):
            return True

        orig_cls = current
        _ORIGINAL_INFERENCE_SESSION = orig_cls

        if isinstance(orig_cls, type):
            class _SessionProxyMeta(type):
                def __call__(cls, *args: Any, **kwargs: Any) -> Any:
                    return _create_webgpu_aware_session(ort, orig_cls, *args, **kwargs)

                def __instancecheck__(cls, instance: Any) -> bool:
                    return isinstance(instance, orig_cls)

                def __subclasscheck__(cls, subclass: type) -> bool:
                    return issubclass(subclass, orig_cls)

            class _WebGpuInferenceSessionProxy(metaclass=_SessionProxyMeta):
                _audiomuse_webgpu_hooked = True
                _audiomuse_original_cls = orig_cls

            ort.InferenceSession = _WebGpuInferenceSessionProxy
        else:
            def _wrapped_session(*args: Any, **kwargs: Any) -> Any:
                return _create_webgpu_aware_session(ort, orig_cls, *args, **kwargs)

            _wrapped_session._audiomuse_webgpu_hooked = True  # type: ignore[attr-defined]
            _wrapped_session._audiomuse_original_cls = orig_cls  # type: ignore[attr-defined]
            ort.InferenceSession = _wrapped_session

        logger.info("Installed AudioMuse WebGPU ONNX InferenceSession hook.")
        return True


def uninstall_webgpu_session_hook() -> None:
    """Restore original ``onnxruntime.InferenceSession`` (primarily for tests)."""
    global _ORIGINAL_INFERENCE_SESSION
    with _HOOK_LOCK:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            _ORIGINAL_INFERENCE_SESSION = None
            return

        current = getattr(ort, "InferenceSession", None)
        orig = getattr(current, "_audiomuse_original_cls", None) or _ORIGINAL_INFERENCE_SESSION
        if orig is not None:
            ort.InferenceSession = orig
        _ORIGINAL_INFERENCE_SESSION = None
