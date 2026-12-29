from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest import mock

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
        with (
            mock.patch.dict(os.environ, {"AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "false"}, clear=False),
            self.assertRaises(WhisperCppVulkanError),
        ):
            asr.load_whisper_model()

        with self.assertRaises(WhisperCppVulkanError):
            asr.transcribe("/tmp/audio.mp3")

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
