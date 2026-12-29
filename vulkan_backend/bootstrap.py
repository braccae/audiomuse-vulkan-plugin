"""Self-contained install/bootstrap helpers for the Vulkan backend plugin.

Handles what can safely be fetched inside a non-root worker container:
- Ensures the plugin data directory exists (``AUDIOMUSE_VULKAN_DATA_DIR``).
- Downloads the configured GGML Whisper model if missing (atomic write).
- Optionally downloads a prebuilt ``whisper-cli`` archive/binary when
  ``AUDIOMUSE_WHISPER_BINARY_URL`` is configured.
- Probes for ``libvulkan.so.1`` and logs a clear diagnostic if system Vulkan
  runtime libraries are missing from the container image.
"""

from __future__ import annotations

import ctypes.util
import hashlib
import logging
import os
import shutil
import stat
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL_NAME = "ggml-base.bin"
DEFAULT_WHISPER_MODEL_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
)
DEFAULT_USER_AGENT = "audiomuse-vulkan-plugin/0.2.0"


def get_data_dir() -> Path:
    """Return the writable directory for plugin-managed binaries and models."""
    override = os.environ.get("AUDIOMUSE_VULKAN_DATA_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "audiomuse-vulkan-backend"
    return Path.home() / ".local" / "share" / "audiomuse-vulkan-backend"


def default_model_path() -> Path:
    """Return the resolved Whisper GGML model path (env override or managed)."""
    explicit = os.environ.get("AUDIOMUSE_WHISPER_MODEL_PATH")
    if explicit:
        return Path(explicit).expanduser()
    return get_data_dir() / "models" / DEFAULT_WHISPER_MODEL_NAME


def default_whisper_bin() -> str:
    """Return the resolved ``whisper-cli`` binary path."""
    explicit = os.environ.get("AUDIOMUSE_WHISPER_BIN")
    if explicit:
        return explicit
    managed = get_data_dir() / "bin" / "whisper-cli"
    if managed.is_file():
        return str(managed)
    return "whisper-cli"


def has_libvulkan() -> bool:
    """Return True if ``libvulkan.so.1`` (or ``vulkan``) is discoverable."""
    if ctypes.util.find_library("vulkan"):
        return True
    for candidate in (
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
        "/usr/lib/libvulkan.so.1",
    ):
        if Path(candidate).is_file():
            return True
    return False


def download_file_atomic(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    timeout: int = 300,
) -> Path:
    """Download ``url`` to ``dest`` via a temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.part")

    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    hasher = hashlib.sha256()

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                hasher.update(chunk)

        if expected_sha256:
            actual = hasher.hexdigest().lower()
            expected = expected_sha256.removeprefix("sha256:").strip().lower()
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {url}: expected {expected}, got {actual}"
                )

        tmp_path.replace(dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def ensure_whisper_model(
    model_path: Path | None = None,
    model_url: str | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Ensure the GGML Whisper model exists locally, downloading it if missing."""
    target = model_path or default_model_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    url = model_url or os.environ.get("AUDIOMUSE_WHISPER_MODEL_URL", DEFAULT_WHISPER_MODEL_URL)
    sha = expected_sha256 or os.environ.get("AUDIOMUSE_WHISPER_MODEL_SHA256")
    logger.info("Downloading Whisper GGML model from %s -> %s", url, target)
    return download_file_atomic(url, target, expected_sha256=sha)


def ensure_whisper_binary(binary_url: str | None = None) -> Path | None:
    """Download a prebuilt ``whisper-cli`` binary if configured and missing."""
    current = default_whisper_bin()
    if shutil.which(current) or Path(current).is_file():
        return Path(shutil.which(current) or current)

    url = binary_url or os.environ.get("AUDIOMUSE_WHISPER_BINARY_URL")
    if not url:
        return None

    dest = get_data_dir() / "bin" / "whisper-cli"
    sha = os.environ.get("AUDIOMUSE_WHISPER_BINARY_SHA256")
    logger.info("Downloading whisper-cli binary from %s -> %s", url, dest)
    download_file_atomic(url, dest, expected_sha256=sha)
    dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


def run_install_bootstrap() -> dict[str, str | bool]:
    """Run install-time bootstrap called from AudioMuse-AI ``ctx.on_install``."""
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, str | bool] = {
        "data_dir": str(data_dir),
        "libvulkan_present": has_libvulkan(),
        "whisper_model_ready": False,
        "whisper_bin_ready": False,
    }

    if not summary["libvulkan_present"]:
        logger.warning(
            "libvulkan.so.1 not found in this container. Python dependencies "
            "were installed, but Vulkan execution also requires system "
            "libvulkan1 + a Vulkan ICD (e.g. mesa-vulkan-drivers) and --device /dev/dri."
        )

    auto_download = os.environ.get("AUDIOMUSE_VULKAN_AUTO_DOWNLOAD", "true").strip().lower()
    if auto_download in {"1", "true", "yes", "on"}:
        try:
            model_path = ensure_whisper_model()
            summary["whisper_model_ready"] = model_path.is_file()
        except Exception:
            logger.exception("Failed to download Whisper GGML model during install.")

        try:
            bin_path = ensure_whisper_binary()
            summary["whisper_bin_ready"] = bin_path is not None and bin_path.is_file()
        except Exception:
            logger.exception("Failed to download whisper-cli binary during install.")

    return summary
