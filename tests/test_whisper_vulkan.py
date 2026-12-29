from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest import mock

import vulkan_backend
from vulkan_backend import bootstrap
from vulkan_backend.whisper_vulkan import (
    WhisperCppVulkanASR,
    WhisperCppVulkanError,
)


class _FakePopen:
    """Minimal Popen double supporting communicate(), poll(), terminate(), kill()."""

    def __init__(
        self,
        cmd: list[str],
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        on_communicate: Any = None,
    ) -> None:
        self.cmd = cmd
        self.returncode: int | None = None
        self._final_rc = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._on_communicate = on_communicate
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        if callable(self._on_communicate):
            self._on_communicate(self.cmd, timeout)
        self.returncode = self._final_rc
        return self._stdout, self._stderr

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode if self.returncode is not None else 0


class TestWhisperCppVulkan(unittest.TestCase):
    def test_satisfies_audiomuse_asr_backend_contract(self) -> None:
        asr = WhisperCppVulkanASR(
            model_path="/models/ggml-base.bin",
            binary_path="/usr/local/bin/whisper-cli",
        )
        required_methods = ("load_whisper_model", "transcribe", "is_loaded", "unload")
        for method_name in required_methods:
            self.assertTrue(
                callable(getattr(asr, method_name, None)),
                f"Missing required ASR method: {method_name}",
            )

    def test_lifecycle_load_is_loaded_and_unload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "ggml-base.bin"
            model.write_bytes(b"stub-model")
            fake_bin = Path(tmpdir) / "whisper-cli"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            asr = WhisperCppVulkanASR(
                model_path=str(model),
                binary_path=str(fake_bin),
            )
            self.assertFalse(asr.is_loaded())
            self.assertTrue(asr.load_whisper_model())
            self.assertTrue(asr.is_loaded())
            asr.unload()
            self.assertFalse(asr.is_loaded())

    def test_build_command_default_override_and_no_gpu(self) -> None:
        asr = WhisperCppVulkanASR(
            model_path="/models/ggml-base.bin",
            binary_path="/usr/local/bin/whisper-cli",
            language="auto",
            threads=6,
        )
        cmd = asr.build_command("/tmp/in.wav", "/tmp/out")
        self.assertEqual(cmd[0], "/usr/local/bin/whisper-cli")
        self.assertEqual(cmd[cmd.index("-l") + 1], "auto")
        self.assertIn("-oj", cmd)
        self.assertNotIn("-ng", cmd)

        cmd_override = asr.build_command("/tmp/in.wav", "/tmp/out", language="es")
        self.assertEqual(cmd_override[cmd_override.index("-l") + 1], "es")

        asr_cpu = WhisperCppVulkanASR(
            model_path="/models/ggml-base.bin",
            no_gpu=True,
        )
        self.assertIn("-ng", asr_cpu.build_command("/tmp/in.wav", "/tmp/out"))

    def test_parse_json_output(self) -> None:
        payload = {
            "result": {"language": "en"},
            "transcription": [
                {"offsets": {"from": 0, "to": 1500}, "text": " Hello world "},
                {"offsets": {"from": 1500, "to": 3000}, "text": ""},
                {"offsets": {"from": 3000, "to": 4500}, "text": "Again."},
            ],
        }
        res = WhisperCppVulkanASR.parse_json_output(payload)
        self.assertEqual(res.language, "en")
        self.assertEqual(res.text, "Hello world Again.")
        self.assertEqual(len(res.segments), 2)
        self.assertAlmostEqual(res.segments[0]["start"], 0.0)
        self.assertAlmostEqual(res.segments[0]["end"], 1.5)

    def test_missing_binary_raises(self) -> None:
        asr = WhisperCppVulkanASR(
            model_path="/nonexistent/model.bin",
            binary_path="/nonexistent/whisper-cli",
        )
        with mock.patch.dict(os.environ, {"AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "false"}, clear=False):
            with self.assertRaises(WhisperCppVulkanError):
                asr.load_whisper_model()

            with self.assertRaises(WhisperCppVulkanError):
                asr.transcribe("/tmp/audio.mp3")

    def test_transcribe_lazily_downloads_on_fresh_volume_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            managed_bin = data_dir / "bin" / "whisper-cli"
            managed_model = data_dir / "models" / "ggml-base.bin"

            def fake_ensure_bin() -> Path:
                managed_bin.parent.mkdir(parents=True, exist_ok=True)
                managed_bin.write_text("#!/bin/sh\n", encoding="utf-8")
                return managed_bin

            def fake_ensure_model(model_path: Path | None = None) -> Path:
                target = model_path or managed_model
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ggml-base-stub")
                return target

            seen_cmds: list[list[str]] = []

            def on_comm(cmd: list[str], _timeout: float | None) -> None:
                seen_cmds.append(cmd)
                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {"offsets": {"from": 0, "to": 1000}, "text": "Lazy lyric"}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            asr = WhisperCppVulkanASR(
                model_path=str(managed_model),
                binary_path="whisper-cli",
                ffmpeg_path="/nonexistent/ffmpeg",
            )
            audio_clip = [0.0] * 16000

            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "AUDIOMUSE_VULKAN_DATA_DIR": str(data_dir),
                        "AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "true",
                        "AUDIOMUSE_WHISPER_BIN": "",
                    },
                    clear=False,
                ),
                mock.patch("vulkan_backend.whisper_vulkan.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_binary",
                    side_effect=fake_ensure_bin,
                ) as bin_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_model",
                    side_effect=fake_ensure_model,
                ) as model_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.subprocess.Popen",
                    side_effect=lambda cmd, **kw: _FakePopen(cmd, on_communicate=on_comm),
                ),
            ):
                first = asr.transcribe(audio_clip, 16000)
                second = asr.transcribe(audio_clip, 16000)

            bin_mock.assert_called_once()
            model_mock.assert_called_once()
            self.assertEqual(asr.binary_path, str(managed_bin))
            self.assertEqual(asr.model_path, str(managed_model))
            self.assertEqual(first["text"], "Lazy lyric")
            self.assertEqual(second["text"], "Lazy lyric")
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[0][0], str(managed_bin))
            self.assertEqual(seen_cmds[0][seen_cmds[0].index("-m") + 1], str(managed_model))

    def test_transcribe_lazy_download_is_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            managed_bin = data_dir / "bin" / "whisper-cli"
            managed_model = data_dir / "models" / "ggml-base.bin"

            def slow_ensure_bin() -> Path:
                time.sleep(0.05)
                managed_bin.parent.mkdir(parents=True, exist_ok=True)
                managed_bin.write_text("#!/bin/sh\n", encoding="utf-8")
                return managed_bin

            def slow_ensure_model(model_path: Path | None = None) -> Path:
                time.sleep(0.05)
                target = model_path or managed_model
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ggml-base-stub")
                return target

            def on_comm(cmd: list[str], _timeout: float | None) -> None:
                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {"offsets": {"from": 0, "to": 500}, "text": "Threaded"}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            asr = WhisperCppVulkanASR(
                model_path=str(managed_model),
                binary_path="whisper-cli",
                ffmpeg_path="/nonexistent/ffmpeg",
            )
            results: list[dict[str, Any]] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def run_once() -> None:
                try:
                    barrier.wait()
                    results.append(asr.transcribe([0.0] * 16000, 16000))
                except BaseException as exc:
                    errors.append(exc)

            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "AUDIOMUSE_VULKAN_DATA_DIR": str(data_dir),
                        "AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "true",
                        "AUDIOMUSE_WHISPER_BIN": "",
                    },
                    clear=False,
                ),
                mock.patch("vulkan_backend.whisper_vulkan.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_binary",
                    side_effect=slow_ensure_bin,
                ) as bin_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_model",
                    side_effect=slow_ensure_model,
                ) as model_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.subprocess.Popen",
                    side_effect=lambda cmd, **kw: _FakePopen(cmd, on_communicate=on_comm),
                ),
            ):
                threads = [threading.Thread(target=run_once) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 4)
            bin_mock.assert_called_once()
            model_mock.assert_called_once()

    def test_transcribe_wraps_lazy_download_error_as_whisper_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            asr = WhisperCppVulkanASR(
                model_path=str(Path(tmpdir) / "models" / "ggml-base.bin"),
                binary_path="whisper-cli",
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "AUDIOMUSE_VULKAN_DATA_DIR": tmpdir,
                        "AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "true",
                        "AUDIOMUSE_WHISPER_BIN": "",
                    },
                    clear=False,
                ),
                mock.patch("vulkan_backend.whisper_vulkan.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_binary",
                    side_effect=OSError("network unreachable"),
                ),
                self.assertRaisesRegex(WhisperCppVulkanError, "auto-download failed"),
            ):
                asr.transcribe([0.0] * 16000, 16000)

    def test_fresh_worker_volume_downloads_once_and_persists_across_restart(self) -> None:
        class _FakeWorkerCtx:
            def __init__(self) -> None:
                self.asr_factory: Any = None

            def on_install(self, _fn: Any) -> None:
                # Workers syncing the zip into /app/plugin/installed do NOT call on_install().
                pass

            def register_analysis_provider(self, component: str, factory: Any) -> None:
                if component == "asr":
                    self.asr_factory = factory

        with tempfile.TemporaryDirectory() as tmpdir:
            installed_pkg = Path(tmpdir) / "app" / "plugin" / "installed" / "vulkan_backend"
            installed_pkg.mkdir(parents=True)
            expected_data_dir = installed_pkg / "data"
            expected_bin = expected_data_dir / "bin" / "whisper-cli"
            expected_model = expected_data_dir / "models" / "ggml-base.bin"

            def fake_ensure_bin() -> Path:
                expected_bin.parent.mkdir(parents=True, exist_ok=True)
                expected_bin.write_text("#!/bin/sh\n", encoding="utf-8")
                return expected_bin

            def fake_ensure_model(model_path: Path | None = None) -> Path:
                target = model_path or expected_model
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ggml-base-stub")
                return target

            def on_comm(cmd: list[str], _timeout: float | None) -> None:
                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {"offsets": {"from": 0, "to": 1000}, "text": "Persisted"}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            env = {
                "AUDIOMUSE_VULKAN_ONNX": "false",
                "AUDIOMUSE_VULKAN_WHISPER": "true",
                "AUDIOMUSE_VULKAN_DATA_DIR": "",
                "AUDIOMUSE_WHISPER_BIN": "",
                "AUDIOMUSE_WHISPER_MODEL_PATH": "",
                "AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "true",
            }
            orig_get_data_dir = bootstrap.get_data_dir

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch(
                    "vulkan_backend.bootstrap.get_data_dir",
                    side_effect=lambda: orig_get_data_dir(package_dir=installed_pkg),
                ),
                mock.patch("vulkan_backend.whisper_vulkan.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_binary",
                    side_effect=fake_ensure_bin,
                ) as bin_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.ensure_whisper_model",
                    side_effect=fake_ensure_model,
                ) as model_mock,
                mock.patch(
                    "vulkan_backend.whisper_vulkan.subprocess.Popen",
                    side_effect=lambda cmd, **kw: _FakePopen(cmd, on_communicate=on_comm),
                ),
            ):
                # Boot 1: fresh worker volume without on_install()
                ctx1 = _FakeWorkerCtx()
                vulkan_backend.register(ctx1)
                asr1 = ctx1.asr_factory()
                self.assertEqual(asr1.binary_path, "whisper-cli")
                self.assertEqual(asr1.model_path, str(expected_model))
                res1 = asr1.transcribe([0.0] * 16000, 16000)
                self.assertEqual(res1["text"], "Persisted")
                self.assertEqual(asr1.binary_path, str(expected_bin))
                bin_mock.assert_called_once()
                model_mock.assert_called_once()

                # Boot 2: simulated container restart with persisted /app/plugin/installed volume
                ctx2 = _FakeWorkerCtx()
                vulkan_backend.register(ctx2)
                asr2 = ctx2.asr_factory()
                self.assertEqual(asr2.binary_path, str(expected_bin))
                self.assertEqual(asr2.model_path, str(expected_model))
                res2 = asr2.transcribe([0.0] * 16000, 16000)
                self.assertEqual(res2["text"], "Persisted")
                # Still only called once total across both worker boots
                bin_mock.assert_called_once()
                model_mock.assert_called_once()

    def test_transcribe_numpy_16khz_skips_ffmpeg_and_returns_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "ggml-base.bin"
            model.write_bytes(b"stub")
            fake_bin = Path(tmpdir) / "whisper-cli"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            asr = WhisperCppVulkanASR(
                model_path=str(model),
                binary_path=str(fake_bin),
                ffmpeg_path="/nonexistent/ffmpeg",
            )

            seen_wav_params: dict[str, int] = {}

            def on_comm(cmd: list[str], _timeout: float | None) -> None:
                self.assertEqual(cmd[0], str(fake_bin))
                wav_path = cmd[cmd.index("-f") + 1]
                with wave.open(wav_path, "rb") as wf:
                    seen_wav_params["channels"] = wf.getnchannels()
                    seen_wav_params["sampwidth"] = wf.getsampwidth()
                    seen_wav_params["framerate"] = wf.getframerate()
                    seen_wav_params["nframes"] = wf.getnframes()

                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {"offsets": {"from": 0, "to": 1000}, "text": "Test lyric"}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            try:
                import numpy as np  # type: ignore[import-not-found]

                audio_clip: Any = np.zeros(16000, dtype=np.float32)
            except ImportError:
                audio_clip = [0.0] * 16000

            with mock.patch(
                "vulkan_backend.whisper_vulkan.subprocess.Popen",
                side_effect=lambda cmd, **kw: _FakePopen(cmd, on_communicate=on_comm),
            ) as popen_mock:
                result = asr.transcribe(audio_clip, 16000, language=None)

            # Only whisper-cli was invoked — ffmpeg was skipped on the 16 kHz fast path.
            self.assertEqual(popen_mock.call_count, 1)
            self.assertEqual(
                seen_wav_params,
                {"channels": 1, "sampwidth": 2, "framerate": 16000, "nframes": 16000},
            )
            self.assertIsInstance(result, dict)
            self.assertEqual(result["text"], "Test lyric")
            self.assertEqual(result["language"], "en")
            self.assertAlmostEqual(result["duration"], 1.0)
            self.assertNotIn("avg_logprob", result)

    def test_transcribe_file_path_backwards_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "ggml-base.bin"
            model.write_bytes(b"stub")
            fake_bin = Path(tmpdir) / "whisper-cli"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            audio = Path(tmpdir) / "track.wav"
            audio.write_bytes(b"RIFF")

            asr = WhisperCppVulkanASR(
                model_path=str(model),
                binary_path=str(fake_bin),
                ffmpeg_path="/nonexistent/ffmpeg",
            )

            def on_comm(cmd: list[str], _timeout: float | None) -> None:
                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {"offsets": {"from": 0, "to": 1500}, "text": "File lyric"}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            with mock.patch(
                "vulkan_backend.whisper_vulkan.subprocess.Popen",
                side_effect=lambda cmd, **kw: _FakePopen(cmd, on_communicate=on_comm),
            ):
                result = asr.transcribe(str(audio))

            self.assertIsInstance(result, dict)
            self.assertEqual(result["text"], "File lyric")
            self.assertEqual(result["language"], "en")
            self.assertAlmostEqual(result["duration"], 1.5)

    def test_subprocess_terminated_on_timeout_and_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "ggml-base.bin"
            model.write_bytes(b"stub")
            fake_bin = Path(tmpdir) / "whisper-cli"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            audio = Path(tmpdir) / "track.wav"
            audio.write_bytes(b"RIFF")

            asr = WhisperCppVulkanASR(
                model_path=str(model),
                binary_path=str(fake_bin),
                ffmpeg_path="/nonexistent/ffmpeg",
                timeout_seconds=1,
            )

            # 1) TimeoutExpired terminates child and raises WhisperCppVulkanError
            timeout_proc = _FakePopen(
                ["whisper-cli"],
                on_communicate=lambda cmd, t: (_ for _ in ()).throw(
                    subprocess.TimeoutExpired(cmd, timeout=1)
                ),
            )
            with (
                mock.patch("vulkan_backend.whisper_vulkan.subprocess.Popen", return_value=timeout_proc),
                self.assertRaises(WhisperCppVulkanError),
            ):
                asr.transcribe(str(audio))
            self.assertTrue(timeout_proc.terminated)

            # 2) Signal/BaseException (e.g., AudioMuse-AI 300s SIGALRM) terminates child and propagates
            class _AlarmInterrupt(BaseException):
                pass

            sig_proc = _FakePopen(
                ["whisper-cli"],
                on_communicate=lambda cmd, t: (_ for _ in ()).throw(_AlarmInterrupt("SIGALRM")),
            )
            with (
                mock.patch("vulkan_backend.whisper_vulkan.subprocess.Popen", return_value=sig_proc),
                self.assertRaises(_AlarmInterrupt),
            ):
                asr.transcribe(str(audio))
            self.assertTrue(sig_proc.terminated)


if __name__ == "__main__":
    unittest.main()
