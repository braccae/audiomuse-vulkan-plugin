"""whisper.cpp Vulkan ASR backend wrapper for AudioMuse-AI lyrics pipeline."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptResult:
    """Normalized transcription output."""

    text: str
    language: str = ""
    segments: list[dict[str, Any]] = field(default_factory=list)


class WhisperCppVulkanError(RuntimeError):
    """Raised when whisper.cpp invocation fails."""


class WhisperCppVulkanASR:
    """Subprocess-backed ASR engine using ``whisper-cli`` compiled with Vulkan.

    AudioMuse-AI's built-in lyrics pipeline relies on PyTorch/TorchAudio, which
    cannot run on pre-AVX2 CPUs (``-noavx2`` image) or Vulkan GPUs. Delegating
    transcription to ``whisper.cpp`` built with ``-DGGML_VULKAN=1`` keeps the
    worker free of PyTorch/CUDA while utilizing Intel/AMD/NVIDIA GPUs via Vulkan.
    """

    def __init__(
        self,
        model_path: str,
        binary_path: str = "whisper-cli",
        ffmpeg_path: str = "ffmpeg",
        language: str = "auto",
        threads: int = 4,
        timeout_seconds: int = 600,
        no_gpu: bool = False,
    ) -> None:
        self.model_path = model_path
        self.binary_path = binary_path
        self.ffmpeg_path = ffmpeg_path
        self.language = language
        self.threads = max(1, int(threads))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.no_gpu = no_gpu

    def build_command(self, wav_path: str, output_prefix: str) -> list[str]:
        """Construct the ``whisper-cli`` command line for a 16 kHz mono WAV."""
        cmd = [
            self.binary_path,
            "-m",
            self.model_path,
            "-f",
            wav_path,
            "-t",
            str(self.threads),
            "-l",
            self.language,
            "-oj",
            "-of",
            output_prefix,
            "-np",
        ]
        if self.no_gpu:
            cmd.append("-ng")
        return cmd

    def _ensure_available(self) -> None:
        if not shutil.which(self.binary_path) and not Path(self.binary_path).is_file():
            raise WhisperCppVulkanError(f"whisper-cli binary not found: {self.binary_path}")
        if not Path(self.model_path).is_file():
            raise WhisperCppVulkanError(f"GGML model file not found: {self.model_path}")

    def _prepare_wav(self, audio_path: str, tmpdir: str) -> str:
        """Convert arbitrary audio input to 16 kHz mono PCM WAV via ffmpeg."""
        if not shutil.which(self.ffmpeg_path) and not Path(self.ffmpeg_path).is_file():
            if audio_path.lower().endswith(".wav"):
                return audio_path
            raise WhisperCppVulkanError(
                f"ffmpeg not found ({self.ffmpeg_path}) and input is not WAV: {audio_path}"
            )

        out_wav = os.path.join(tmpdir, "input_16k.wav")
        cmd = [
            self.ffmpeg_path,
            "-nostdin",
            "-y",
            "-i",
            audio_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_wav,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise WhisperCppVulkanError(
                f"ffmpeg conversion failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return out_wav

    @staticmethod
    def parse_json_output(payload: dict[str, Any]) -> TranscriptResult:
        """Parse ``whisper-cli -oj`` JSON output into a ``TranscriptResult``."""
        result_meta = payload.get("result") or {}
        language = str(result_meta.get("language") or "")

        segments: list[dict[str, Any]] = []
        texts: list[str] = []
        for entry in payload.get("transcription") or []:
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            offsets = entry.get("offsets") or {}
            start_ms = offsets.get("from")
            end_ms = offsets.get("to")
            segments.append(
                {
                    "text": text,
                    "start": (start_ms / 1000.0) if isinstance(start_ms, (int, float)) else None,
                    "end": (end_ms / 1000.0) if isinstance(end_ms, (int, float)) else None,
                }
            )
            texts.append(text)

        return TranscriptResult(
            text=" ".join(texts).strip(),
            language=language,
            segments=segments,
        )

    def transcribe(self, audio_path: str) -> TranscriptResult:
        """Transcribe an audio file using ``whisper-cli`` on Vulkan."""
        self._ensure_available()

        with tempfile.TemporaryDirectory(prefix="audiomuse_whisper_vk_") as tmpdir:
            wav_path = self._prepare_wav(audio_path, tmpdir)
            output_prefix = os.path.join(tmpdir, "transcript")
            cmd = self.build_command(wav_path=wav_path, output_prefix=output_prefix)

            logger.debug("Running whisper.cpp: %s", " ".join(cmd))
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                raise WhisperCppVulkanError(
                    f"whisper-cli failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )

            json_path = Path(f"{output_prefix}.json")
            if json_path.is_file():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                return self.parse_json_output(payload)

            fallback_text = proc.stdout.strip()
            return TranscriptResult(text=fallback_text, language=self.language)
