"""whisper.cpp Vulkan ASR backend wrapper for AudioMuse-AI lyrics pipeline."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bootstrap import (
    default_whisper_bin,
    ensure_whisper_binary,
    ensure_whisper_model,
)

logger = logging.getLogger(__name__)

_ASSET_LOCK = threading.Lock()


@dataclass(frozen=True)
class TranscriptResult:
    """Normalized transcription output."""

    text: str
    language: str = ""
    segments: list[dict[str, Any]] = field(default_factory=list)


class WhisperCppVulkanError(RuntimeError):
    """Raised when whisper.cpp invocation fails."""


def _auto_download_enabled() -> bool:
    raw = os.environ.get("AUDIOMUSE_VULKAN_AUTO_DOWNLOAD", "true")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _terminate_process(proc: subprocess.Popen[Any]) -> None:
    """Ensure a child subprocess is cleanly terminated and reaped."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    except OSError:
        pass


class WhisperCppVulkanASR:
    """Subprocess-backed ASR engine using ``whisper-cli`` compiled with Vulkan.

    Implements AudioMuse-AI's ``lyrics/_asr_backend.py`` contract:
    - ``load_whisper_model() -> bool``
    - ``transcribe(wav, sr=16000, language=None) -> dict``
    - ``is_loaded() -> bool``
    - ``unload() -> None``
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
        self._loaded = False

    def _binary_exists(self) -> bool:
        if shutil.which(self.binary_path):
            return True
        path = Path(self.binary_path)
        return path.is_file() and path.stat().st_size > 0

    def _model_exists(self) -> bool:
        if not self.model_path:
            return False
        path = Path(self.model_path)
        return path.is_file() and path.stat().st_size > 0

    def load_whisper_model(self) -> bool:
        """Verify (or lazily auto-download) ``whisper-cli`` and the GGML model."""
        self._ensure_available()
        self._loaded = True
        return True

    def is_loaded(self) -> bool:
        """Return True if the model has been loaded and assets are present."""
        return bool(self._loaded and self._binary_exists() and self._model_exists())

    def unload(self) -> None:
        """Mark the backend unloaded (no resident GPU weights to free)."""
        self._loaded = False

    def build_command(
        self,
        wav_path: str,
        output_prefix: str,
        language: str | None = None,
    ) -> list[str]:
        """Construct the ``whisper-cli`` command line for a 16 kHz mono WAV."""
        effective_lang = (
            language.strip()
            if isinstance(language, str) and language.strip()
            else self.language
        )
        cmd = [
            self.binary_path,
            "-m",
            self.model_path,
            "-f",
            wav_path,
            "-t",
            str(self.threads),
            "-l",
            effective_lang,
            "-oj",
            "-of",
            output_prefix,
            "-np",
        ]
        if self.no_gpu:
            cmd.append("-ng")
        return cmd

    def _ensure_available(self) -> None:
        """Ensure ``whisper-cli`` and the GGML model exist on disk.

        Workers that auto-sync the plugin zip into ``/app/plugin/installed``
        do not execute ``on_install()`` and may invoke ``transcribe()`` before
        calling ``load_whisper_model()``. This method lazily resolves or
        downloads missing assets in a thread-safe, idempotent manner and
        updates ``self.binary_path`` and ``self.model_path`` when resolved to
        managed paths.
        """
        if self._binary_exists() and self._model_exists():
            return

        with _ASSET_LOCK:
            if not self._binary_exists():
                if self.binary_path == "whisper-cli":
                    managed_bin = default_whisper_bin()
                    if managed_bin != self.binary_path and (
                        shutil.which(managed_bin)
                        or (Path(managed_bin).is_file() and Path(managed_bin).stat().st_size > 0)
                    ):
                        self.binary_path = managed_bin

                if not self._binary_exists() and _auto_download_enabled():
                    try:
                        downloaded_bin = ensure_whisper_binary()
                    except Exception as exc:
                        raise WhisperCppVulkanError(
                            f"whisper-cli binary not found ({self.binary_path}) "
                            f"and auto-download failed: {exc}"
                        ) from exc
                    if downloaded_bin is not None:
                        self.binary_path = str(downloaded_bin)

            if not self._binary_exists():
                raise WhisperCppVulkanError(f"whisper-cli binary not found: {self.binary_path}")

            if not self._model_exists():
                if _auto_download_enabled():
                    try:
                        target_model = Path(self.model_path) if self.model_path else None
                        downloaded_model = ensure_whisper_model(model_path=target_model)
                    except Exception as exc:
                        raise WhisperCppVulkanError(
                            f"GGML model file not found ({self.model_path}) "
                            f"and auto-download failed: {exc}"
                        ) from exc
                    if downloaded_model is not None:
                        self.model_path = str(downloaded_model)

            if not self._model_exists():
                raise WhisperCppVulkanError(f"GGML model file not found: {self.model_path}")

    def _run_subprocess(self, cmd: list[str], label: str) -> tuple[int, str, str]:
        """Run a subprocess via ``Popen`` and kill it on timeout or signal interrupt."""
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            return proc.returncode, stdout, stderr
        except subprocess.TimeoutExpired as exc:
            _terminate_process(proc)
            raise WhisperCppVulkanError(
                f"{label} timed out after {self.timeout_seconds}s"
            ) from exc
        except BaseException:
            _terminate_process(proc)
            raise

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
        rc, _stdout, stderr = self._run_subprocess(cmd, label="ffmpeg")
        if rc != 0:
            raise WhisperCppVulkanError(f"ffmpeg conversion failed (rc={rc}): {stderr.strip()}")
        return out_wav

    def _write_array_wav(self, wav: Any, sr: int, tmpdir: str) -> tuple[str, float]:
        """Write a float/int numpy audio array (or sequence) to 16-bit mono PCM WAV.

        Skips ``ffmpeg`` when ``sr == 16000``; resamples via ``ffmpeg`` otherwise.
        Returns ``(wav_path, duration_seconds)``.
        """
        sample_rate = int(sr)
        if sample_rate <= 0:
            raise WhisperCppVulkanError(f"Invalid sample rate: {sr}")

        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            import array as py_array

            samples = [float(x) for x in wav]
            duration = float(len(samples)) / float(sample_rate) if samples else 0.0
            pcm_vals = py_array.array(
                "h",
                (int(max(-1.0, min(1.0, s)) * 32767.0) for s in samples),
            )
            pcm_bytes = pcm_vals.tobytes()
        else:
            arr = np.asarray(wav)
            if arr.ndim == 2:
                # Handle both (samples, channels) and (channels, samples).
                axis = 0 if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else 1
                arr = arr.mean(axis=axis)
            elif arr.ndim > 2:
                arr = arr.reshape(-1)

            duration = float(arr.shape[0]) / float(sample_rate) if arr.shape[0] else 0.0

            if np.issubdtype(arr.dtype, np.floating):
                clipped = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
                pcm16 = (clipped * 32767.0).astype("<i2")
            elif arr.dtype == np.int16:
                pcm16 = arr.astype("<i2", copy=False)
            else:
                clipped = np.clip(arr.astype(np.float32), -1.0, 1.0)
                pcm16 = (clipped * 32767.0).astype("<i2")
            pcm_bytes = pcm16.tobytes()

        raw_wav = os.path.join(tmpdir, "input_raw.wav")
        with wave.open(raw_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

        if sample_rate == 16000:
            return raw_wav, duration

        resampled_wav = self._prepare_wav(raw_wav, tmpdir)
        return resampled_wav, duration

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

    def _run_whisper_on_wav(
        self,
        wav_path: str,
        tmpdir: str,
        language: str | None = None,
    ) -> TranscriptResult:
        output_prefix = os.path.join(tmpdir, "transcript")
        cmd = self.build_command(
            wav_path=wav_path,
            output_prefix=output_prefix,
            language=language,
        )

        logger.debug("Running whisper.cpp: %s", " ".join(cmd))
        rc, stdout, stderr = self._run_subprocess(cmd, label="whisper-cli")
        if rc != 0:
            raise WhisperCppVulkanError(f"whisper-cli failed (rc={rc}): {stderr.strip()}")

        json_path = Path(f"{output_prefix}.json")
        if json_path.is_file():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            return self.parse_json_output(payload)

        fallback_lang = (
            language.strip()
            if isinstance(language, str) and language.strip()
            else self.language
        )
        return TranscriptResult(text=stdout.strip(), language=fallback_lang)

    def transcribe_file(
        self,
        audio_path: str | os.PathLike[str],
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe an audio file path and return AudioMuse-AI's dict contract."""
        self._ensure_available()
        with tempfile.TemporaryDirectory(prefix="audiomuse_whisper_vk_") as tmpdir:
            wav_path = self._prepare_wav(os.fspath(audio_path), tmpdir)
            res = self._run_whisper_on_wav(wav_path, tmpdir, language=language)

        duration = 0.0
        if res.segments:
            ends = [s["end"] for s in res.segments if isinstance(s.get("end"), (int, float))]
            if ends:
                duration = float(max(ends))

        return {
            "text": res.text,
            "language": res.language,
            "duration": duration,
        }

    def transcribe(
        self,
        wav: Any,
        sr: int = 16000,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe a 1D/2D numpy audio array (or file path) using ``whisper-cli``.

        Returns ``{"text": str, "language": str, "duration": float}`` as expected
        by AudioMuse-AI's ``lyrics/lyrics_transcriber.py``. Deliberately omits
        ``avg_logprob`` so the confidence gate is cleanly skipped when token
        log-probabilities are not computed.
        """
        if isinstance(wav, (str, os.PathLike)):
            return self.transcribe_file(wav, language=language)

        self._ensure_available()
        with tempfile.TemporaryDirectory(prefix="audiomuse_whisper_vk_") as tmpdir:
            wav_path, duration = self._write_array_wav(wav, sr, tmpdir)
            res = self._run_whisper_on_wav(wav_path, tmpdir, language=language)

        return {
            "text": res.text,
            "language": res.language,
            "duration": duration,
        }
