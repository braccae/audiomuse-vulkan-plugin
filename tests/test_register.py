from __future__ import annotations

import os
import unittest
from unittest import mock

import vulkan_backend


class _FakeContext:
    def __init__(self) -> None:
        self.onnx_calls: list[tuple[str, str]] = []
        self.analysis_calls: list[tuple[str, object]] = []
        self.install_hooks: list[object] = []

    def on_install(self, fn: object) -> None:
        self.install_hooks.append(fn)

    def register_onnx_provider(self, name: str, position: str = "before_cpu") -> None:
        self.onnx_calls.append((name, position))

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
            mock.patch(
                "vulkan_backend.get_available_providers",
                return_value=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            ),
        ):
            vulkan_backend.register(ctx)

        self.assertEqual(len(ctx.install_hooks), 1)
        self.assertEqual(ctx.onnx_calls, [("WebGpuExecutionProvider", "before_cpu")])
        self.assertEqual(len(ctx.analysis_calls), 1)
        self.assertEqual(ctx.analysis_calls[0][0], "asr")

    def test_register_uses_managed_default_model_when_env_unset(self) -> None:
        ctx = _FakeContext()
        with (
            mock.patch.dict(os.environ, {"AUDIOMUSE_WHISPER_MODEL_PATH": ""}, clear=False),
            mock.patch("vulkan_backend.ensure_webgpu_ep_registered", return_value=False),
            mock.patch("vulkan_backend.get_available_providers", return_value=["CPUExecutionProvider"]),
        ):
            vulkan_backend.register(ctx)

        self.assertEqual(len(ctx.install_hooks), 1)
        self.assertEqual(ctx.onnx_calls, [])
        self.assertEqual(len(ctx.analysis_calls), 1)
        self.assertEqual(ctx.analysis_calls[0][0], "asr")


if __name__ == "__main__":
    unittest.main()
