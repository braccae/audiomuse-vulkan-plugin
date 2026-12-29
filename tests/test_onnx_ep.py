from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from vulkan_backend import onnx_ep


class TestOnnxEp(unittest.TestCase):
    def setUp(self) -> None:
        onnx_ep._REGISTERED = False

    def test_get_available_providers_without_ort(self) -> None:
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            self.assertEqual(onnx_ep.get_available_providers(), [])

    def test_ensure_registered_when_already_native(self) -> None:
        fake_ort = types.SimpleNamespace(
            get_available_providers=lambda: ["WebGpuExecutionProvider", "CPUExecutionProvider"],
        )
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            self.assertTrue(onnx_ep.ensure_webgpu_ep_registered())

    def test_ensure_registered_with_plugin_ep_package(self) -> None:
        calls: list[tuple[str, str]] = []
        fake_ort = types.SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider"],
            register_execution_provider_library=lambda name, path: calls.append((name, path)),
        )
        fake_ep = types.SimpleNamespace(
            get_ep_name=lambda: "WebGpuExecutionProvider",
            get_library_path=lambda: "/opt/lib/libonnxruntime_providers_webgpu.so",
        )
        with mock.patch.dict(
            sys.modules,
            {"onnxruntime": fake_ort, "onnxruntime_ep_webgpu": fake_ep},
        ):
            self.assertTrue(onnx_ep.ensure_webgpu_ep_registered())
            self.assertEqual(
                calls,
                [("WebGpuExecutionProvider", "/opt/lib/libonnxruntime_providers_webgpu.so")],
            )

    def test_build_webgpu_session_options_sets_prefer_gpu(self) -> None:
        class FakeOpts:
            def __init__(self) -> None:
                self.policy = None

            def set_provider_selection_policy(self, policy: object) -> None:
                self.policy = policy

        fake_policy = types.SimpleNamespace(PREFER_GPU="PREFER_GPU")
        fake_ort = types.SimpleNamespace(
            SessionOptions=FakeOpts,
            OrtExecutionProviderDevicePolicy=fake_policy,
        )
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            opts = onnx_ep.build_webgpu_session_options(prefer_gpu=True)
            self.assertEqual(opts.policy, "PREFER_GPU")

    def test_serialized_runner_delegates(self) -> None:
        fake_session = mock.Mock()
        fake_session.run.return_value = ["ok"]
        runner = onnx_ep.SerializedVulkanRunner(fake_session)
        out = runner.run(["out"], {"in": 1})
        self.assertEqual(out, ["ok"])
        fake_session.run.assert_called_once_with(["out"], {"in": 1})


if __name__ == "__main__":
    unittest.main()
