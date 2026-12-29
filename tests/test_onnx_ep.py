from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from typing import Any
from unittest import mock

from vulkan_backend import onnx_ep


class TestOnnxEp(unittest.TestCase):
    def setUp(self) -> None:
        onnx_ep._REGISTERED = False
        onnx_ep._REGISTERED_PID = None
        onnx_ep._ORIGINAL_INFERENCE_SESSION = None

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
                self.config: dict[str, str] = {}

            def set_provider_selection_policy(self, policy: object) -> None:
                self.policy = policy

            def get_session_config_entry(self, key: str) -> str:
                if key not in self.config:
                    raise RuntimeError(f"missing {key}")
                return self.config[key]

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.config[key] = value

        fake_policy = types.SimpleNamespace(PREFER_GPU="PREFER_GPU")
        fake_ort = types.SimpleNamespace(
            SessionOptions=FakeOpts,
            OrtExecutionProviderDevicePolicy=fake_policy,
        )
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            opts = onnx_ep.build_webgpu_session_options(prefer_gpu=True)
            self.assertEqual(opts.policy, "PREFER_GPU")
            self.assertEqual(
                opts.config.get("optimization.disable_specified_optimizers"),
                "GemmTransposeFusion",
            )

    def test_serialized_runner_delegates(self) -> None:
        fake_session = mock.Mock()
        fake_session.run.return_value = ["ok"]
        runner = onnx_ep.SerializedVulkanRunner(fake_session)
        out = runner.run(["out"], {"in": 1})
        self.assertEqual(out, ["ok"])
        fake_session.run.assert_called_once_with(["out"], {"in": 1})

    def test_session_hook_attaches_ep_device_and_leaves_cpu_untouched(self) -> None:
        created_calls: list[dict[str, Any]] = []

        class FakeSessionOptions:
            def __init__(self) -> None:
                self.attached_devices: list[Any] = []
                self.attached_opts: dict[str, str] = {}

            def add_provider_for_devices(self, devices: list[Any], opts: dict[str, str]) -> None:
                self.attached_devices = list(devices)
                self.attached_opts = dict(opts)

        class FakeInferenceSession:
            def __init__(
                self,
                path_or_bytes: Any,
                sess_options: Any = None,
                providers: Any = None,
                provider_options: Any = None,
            ) -> None:
                created_calls.append(
                    {
                        "path": path_or_bytes,
                        "sess_options": sess_options,
                        "providers": providers,
                        "provider_options": provider_options,
                    }
                )
                self._providers = (
                    ["WebGpuExecutionProvider", "CPUExecutionProvider"]
                    if sess_options is not None and getattr(sess_options, "attached_devices", None)
                    else ["CPUExecutionProvider"]
                )

            def get_providers(self) -> list[str]:
                return list(self._providers)

            def run(self, output_names: Any, input_feed: Any) -> list[str]:
                return ["result"]

        gpu_dev = types.SimpleNamespace(ep_name="WebGpuExecutionProvider", device_id=0)
        cpu_dev = types.SimpleNamespace(ep_name="CPUExecutionProvider", device_id=0)
        fake_ort = types.SimpleNamespace(
            InferenceSession=FakeInferenceSession,
            SessionOptions=FakeSessionOptions,
            get_available_providers=lambda: ["CPUExecutionProvider"],
            register_execution_provider_library=lambda name, path: None,
            get_ep_devices=lambda: [gpu_dev, cpu_dev],
        )
        fake_ep = types.SimpleNamespace(
            get_ep_name=lambda: "WebGpuExecutionProvider",
            get_library_path=lambda: "/opt/lib/libonnxruntime_providers_webgpu.so",
        )

        with mock.patch.dict(
            sys.modules,
            {"onnxruntime": fake_ort, "onnxruntime_ep_webgpu": fake_ep},
        ):
            self.assertTrue(onnx_ep.install_webgpu_session_hook())
            # Idempotent re-install
            self.assertTrue(onnx_ep.install_webgpu_session_hook())

            # 1) WebGPU requested -> attaches OrtEpDevice and omits providers=/provider_options=
            gpu_sess = fake_ort.InferenceSession(
                "/app/model/musicnn.onnx",
                providers=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertIsInstance(gpu_sess, fake_ort.InferenceSession)
            self.assertEqual(
                gpu_sess.get_providers(),
                ["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertIsNone(created_calls[0]["providers"])
            self.assertIsNone(created_calls[0]["provider_options"])
            self.assertEqual(created_calls[0]["sess_options"].attached_devices, [gpu_dev])
            self.assertTrue(getattr(gpu_sess.run, "_audiomuse_vulkan_serialized", False))

            # 2) CPU-only request -> passed through untouched
            cpu_sess = fake_ort.InferenceSession(
                "/app/model/silero_vad.onnx",
                providers=["CPUExecutionProvider"],
            )
            self.assertEqual(cpu_sess.get_providers(), ["CPUExecutionProvider"])
            self.assertEqual(created_calls[1]["providers"], ["CPUExecutionProvider"])
            self.assertFalse(getattr(cpu_sess.run, "_audiomuse_vulkan_serialized", False))

            onnx_ep.uninstall_webgpu_session_hook()
            self.assertIs(fake_ort.InferenceSession, FakeInferenceSession)

    def test_session_hook_falls_back_to_cpu_on_load_error(self) -> None:
        calls: list[Any] = []

        class FakeSessionOptions:
            def __init__(self) -> None:
                self.attached_devices: list[Any] = []

            def add_provider_for_devices(self, devices: list[Any], opts: dict[str, str]) -> None:
                self.attached_devices = list(devices)

        class FakeInferenceSession:
            def __init__(
                self,
                path_or_bytes: Any,
                sess_options: Any = None,
                providers: Any = None,
                provider_options: Any = None,
            ) -> None:
                calls.append(providers)
                if sess_options is not None and getattr(sess_options, "attached_devices", None):
                    raise RuntimeError("unsupported WebGPU op")
                self._providers = list(providers or ["CPUExecutionProvider"])

            def get_providers(self) -> list[str]:
                return list(self._providers)

        gpu_dev = types.SimpleNamespace(ep_name="WebGpuExecutionProvider", device_id=0)
        fake_ort = types.SimpleNamespace(
            InferenceSession=FakeInferenceSession,
            SessionOptions=FakeSessionOptions,
            get_available_providers=lambda: ["WebGpuExecutionProvider", "CPUExecutionProvider"],
            get_ep_devices=lambda: [gpu_dev],
        )

        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            onnx_ep.install_webgpu_session_hook()
            sess = fake_ort.InferenceSession(
                "/app/model/problematic.onnx",
                providers=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertEqual(sess.get_providers(), ["CPUExecutionProvider"])
            self.assertEqual(calls, [None, ["CPUExecutionProvider"]])
            onnx_ep.uninstall_webgpu_session_hook()

    def test_session_hook_serializes_concurrent_run_calls(self) -> None:
        active = 0
        max_concurrent = 0
        state_lock = threading.Lock()

        class FakeSessionOptions:
            def add_provider_for_devices(self, devices: list[Any], opts: dict[str, str]) -> None:
                pass

        class FakeInferenceSession:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get_providers(self) -> list[str]:
                return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

            def run(self, output_names: Any, input_feed: Any) -> list[str]:
                nonlocal active, max_concurrent
                with state_lock:
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                time.sleep(0.03)
                with state_lock:
                    active -= 1
                return ["ok"]

        gpu_dev = types.SimpleNamespace(ep_name="WebGpuExecutionProvider", device_id=0)
        fake_ort = types.SimpleNamespace(
            InferenceSession=FakeInferenceSession,
            SessionOptions=FakeSessionOptions,
            get_available_providers=lambda: ["WebGpuExecutionProvider", "CPUExecutionProvider"],
            get_ep_devices=lambda: [gpu_dev],
        )

        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            onnx_ep.install_webgpu_session_hook()
            s1 = fake_ort.InferenceSession("m1.onnx", providers=["WebGpuExecutionProvider"])
            s2 = fake_ort.InferenceSession("m2.onnx", providers=["WebGpuExecutionProvider"])

            t1 = threading.Thread(target=s1.run, args=(None, {}))
            t2 = threading.Thread(target=s2.run, args=(None, {}))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(max_concurrent, 1)
            onnx_ep.uninstall_webgpu_session_hook()

    def test_session_hook_disables_gemm_transpose_fusion_and_preserves_existing(self) -> None:
        created_opts: list[Any] = []

        class FakeSessionOptions:
            def __init__(self) -> None:
                self.attached_devices: list[Any] = []
                self.config: dict[str, str] = {}
                self.add_calls: list[tuple[str, str]] = []

            def add_provider_for_devices(self, devices: list[Any], opts: dict[str, str]) -> None:
                self.attached_devices = list(devices)

            def get_session_config_entry(self, key: str) -> str:
                if key not in self.config:
                    raise RuntimeError(f"missing {key}")
                return self.config[key]

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.add_calls.append((key, value))
                self.config[key] = value

        class FakeInferenceSession:
            def __init__(self, path_or_bytes: Any, sess_options: Any = None, **kwargs: Any) -> None:
                created_opts.append(sess_options)

            def get_providers(self) -> list[str]:
                return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

            def run(self, output_names: Any, input_feed: Any) -> list[str]:
                return ["ok"]

        gpu_dev = types.SimpleNamespace(ep_name="WebGpuExecutionProvider", device_id=0)
        fake_ort = types.SimpleNamespace(
            InferenceSession=FakeInferenceSession,
            SessionOptions=FakeSessionOptions,
            get_available_providers=lambda: ["CPUExecutionProvider"],
            get_ep_devices=lambda: [gpu_dev],
        )

        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            onnx_ep.install_webgpu_session_hook()

            # 1) Default WebGPU session -> disables GemmTransposeFusion
            fake_ort.InferenceSession(
                "/app/model/musicnn_prediction.onnx",
                providers=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertEqual(
                created_opts[0].config.get("optimization.disable_specified_optimizers"),
                "GemmTransposeFusion",
            )

            # 2) Caller already disabled another optimizer -> appended with ';'
            custom_opts = FakeSessionOptions()
            custom_opts.add_session_config_entry(
                "optimization.disable_specified_optimizers", "ConvAddFusion"
            )
            fake_ort.InferenceSession(
                "/app/model/musicnn_prediction.onnx",
                sess_options=custom_opts,
                providers=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertEqual(
                custom_opts.config.get("optimization.disable_specified_optimizers"),
                "ConvAddFusion;GemmTransposeFusion",
            )

            # 3) Caller already disabled GemmTransposeFusion -> no duplicate write
            already_opts = FakeSessionOptions()
            already_opts.add_session_config_entry(
                "optimization.disable_specified_optimizers", "GemmTransposeFusion"
            )
            already_opts.add_calls.clear()
            fake_ort.InferenceSession(
                "/app/model/musicnn_prediction.onnx",
                sess_options=already_opts,
                providers=["WebGpuExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertEqual(already_opts.add_calls, [])

            # 4) CPU-only session -> config untouched
            cpu_opts = FakeSessionOptions()
            fake_ort.InferenceSession(
                "/app/model/silero_vad.onnx",
                sess_options=cpu_opts,
                providers=["CPUExecutionProvider"],
            )
            self.assertEqual(cpu_opts.config, {})

            onnx_ep.uninstall_webgpu_session_hook()


if __name__ == "__main__":
    unittest.main()
