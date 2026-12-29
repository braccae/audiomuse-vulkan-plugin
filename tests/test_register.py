from __future__ import annotations

import os
import unittest
from typing import Any
from unittest import mock

import vulkan_backend


class _FakeContext:
    def __init__(self) -> None:
        self.onnx_calls: list[tuple[str, dict[str, Any]]] = []
        self.analysis_calls: list[tuple[str, object]] = []
        self.install_hooks: list[object] = []

    def on_install(self, fn: object) -> None:
        self.install_hooks.append(fn)

    def register_onnx_provider(
        self,
        name: str,
        position: str = "before_cpu",
        only_models: list[str] | None = None,
        exclude_models: list[str] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"position": position}
        if only_models is not None:
            kwargs["only_models"] = only_models
        if exclude_models is not None:
            kwargs["exclude_models"] = exclude_models
        self.onnx_calls.append((name, kwargs))

    def register_analysis_provider(self, component: str, factory: object) -> None:
        self.analysis_calls.append((component, factory))


class TestRegister(unittest.TestCase):
    def test_register_wires_install_hook_onnx_and_asr(self) -> None:
        ctx = _FakeContext()
        env = {
            "AUDIOMUSE_VULKAN_ONNX": "true",
            "AUDIOMUSE_VULKAN_WHISPER": "true",
            "AUDIOMUSE_WHISPER_MODEL_PATH": "/models/ggml-base.bin",
            "AUDIOMUSE_WHISPER_BIN": "/usr/local/bin/whisper-cli",
        }
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch("vulkan_backend.ensure_webgpu_ep_registered", return_value=True),
            mock.patch("vulkan_backend.install_webgpu_session_hook", return_value=True) as hook_mock,
            mock.patch(
                "vulkan_backend.get_available_providers",
                return_value=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            ),
        ):
            vulkan_backend.register(ctx)

        hook_mock.assert_called_once()
        self.assertEqual(len(ctx.install_hooks), 1)
        self.assertEqual(ctx.onnx_calls, [("WebGpuExecutionProvider", {"position": "before_cpu"})])
        self.assertEqual(len(ctx.analysis_calls), 1)
        self.assertEqual(ctx.analysis_calls[0][0], "asr")

    def test_register_passes_model_scoping_env_vars(self) -> None:
        ctx = _FakeContext()
        env = {
            "AUDIOMUSE_VULKAN_ONNX": "true",
            "AUDIOMUSE_VULKAN_WHISPER": "false",
            "AUDIOMUSE_VULKAN_ONLY_MODELS": "musicnn, clap",
            "AUDIOMUSE_VULKAN_EXCLUDE_MODELS": "beat_this_small",
        }
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch("vulkan_backend.ensure_webgpu_ep_registered", return_value=True),
            mock.patch("vulkan_backend.install_webgpu_session_hook", return_value=True),
            mock.patch(
                "vulkan_backend.get_available_providers",
                return_value=["CPUExecutionProvider"],
            ),
        ):
            vulkan_backend.register(ctx)

        self.assertEqual(
            ctx.onnx_calls,
            [
                (
                    "WebGpuExecutionProvider",
                    {
                        "position": "before_cpu",
                        "only_models": ["musicnn", "clap"],
                        "exclude_models": ["beat_this_small"],
                    },
                )
            ],
        )

    def test_register_uses_managed_default_model_when_env_unset(self) -> None:
        ctx = _FakeContext()
        with (
            mock.patch.dict(os.environ, {"AUDIOMUSE_WHISPER_MODEL_PATH": ""}, clear=False),
            mock.patch("vulkan_backend.ensure_webgpu_ep_registered", return_value=False),
            mock.patch("vulkan_backend.is_webgpu_ep_package_available", return_value=False),
            mock.patch("vulkan_backend.get_available_providers", return_value=["CPUExecutionProvider"]),
        ):
            vulkan_backend.register(ctx)

        self.assertEqual(len(ctx.install_hooks), 1)
        self.assertEqual(ctx.onnx_calls, [])
        self.assertEqual(len(ctx.analysis_calls), 1)
        self.assertEqual(ctx.analysis_calls[0][0], "asr")


if __name__ == "__main__":
    unittest.main()
