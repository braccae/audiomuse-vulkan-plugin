from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vulkan_backend.whisper_vulkan import (
    WhisperCppVulkanASR,
    WhisperCppVulkanError,
)


class TestWhisperCppVulkan(unittest.TestCase):
    def test_build_command_default_and_no_gpu(self) -> None:
        asr = WhisperCppVulkanASR(
            model_path="/models/ggml-base.bin",
            binary_path="/usr/local/bin/whisper-cli",
            language="en",
            threads=6,
        )
        cmd = asr.build_command("/tmp/in.wav", "/tmp/out")
        self.assertEqual(cmd[0], "/usr/local/bin/whisper-cli")
        self.assertIn("-oj", cmd)
        self.assertNotIn("-ng", cmd)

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
        with self.assertRaises(WhisperCppVulkanError):
            asr.transcribe("/tmp/audio.mp3")

    def test_transcribe_writes_and_parses_json(self) -> None:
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

            def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                of_idx = cmd.index("-of")
                prefix = cmd[of_idx + 1]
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
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("vulkan_backend.whisper_vulkan.subprocess.run", side_effect=fake_run):
                result = asr.transcribe(str(audio))

            self.assertEqual(result.text, "Test lyric")
            self.assertEqual(result.language, "en")


if __name__ == "__main__":
    unittest.main()
