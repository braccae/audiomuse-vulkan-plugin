"""Self-contained install/bootstrap helpers for the Vulkan backend plugin.

Handles what can safely be fetched inside a non-root worker container:
- Ensures the plugin data directory exists (``AUDIOMUSE_VULKAN_DATA_DIR``).
- Downloads the configured GGML Whisper model if missing (atomic write).
- Downloads the matching prebuilt static Vulkan ``whisper-cli`` binary from
  the plugin's GitHub Release (selecting ``x86_64``, ``x86_64-noavx2``,
  ``aarch64``, or falling back to ``x86_64-universal``), verified against
  ``SHA256SUMS.txt``.
- Probes for ``libvulkan.so.1`` and logs a clear diagnostic if system Vulkan
  runtime libraries are missing from the container image.
"""

from __future__ import annotations

import ctypes.util
import hashlib
import logging
import os
import platform
import shutil
import stat
import threading
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

PLUGIN_VERSION = "0.4.2"
DEFAULT_RELEASE_BASE_URL = (
    f"https://github.com/braccae/audiomuse-vulkan-plugin/releases/download/v{PLUGIN_VERSION}"
)
DEFAULT_WHISPER_MODEL_NAME = "ggml-base.bin"
DEFAULT_WHISPER_MODEL_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
)
DEFAULT_USER_AGENT = f"audiomuse-vulkan-plugin/{PLUGIN_VERSION}"

ASSET_X86_64 = "whisper-cli-linux-x86_64"
ASSET_X86_64_NOAVX2 = "whisper-cli-linux-x86_64-noavx2"
ASSET_X86_64_UNIVERSAL = "whisper-cli-linux-x86_64-universal"
ASSET_AARCH64 = "whisper-cli-linux-aarch64"

_BINARY_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()


def _is_writable_dir(path: Path) -> bool:
    """Return True if ``path`` (or its existing parent) is a writable directory."""
    try:
        target = path if path.exists() else path.parent
        return target.is_dir() and os.access(target, os.W_OK)
    except OSError:
        return False


def _is_installed_plugin_dir(pkg_dir: Path) -> bool:
    """Return True when running from an installed AudioMuse-AI plugin directory.

    AudioMuse-AI extracts plugin zips into a persistent worker volume such as
    ``/app/plugin/installed/vulkan_backend/``. Keeping managed binaries and
    models under ``<pkg_dir>/data`` prevents re-downloading on container
    restarts, while source checkouts and ``site-packages`` installs fall back
    to XDG / home directories.
    """
    parts_lower = [part.lower() for part in pkg_dir.parts]
    if "site-packages" in parts_lower or "dist-packages" in parts_lower:
        return False
    if len(parts_lower) >= 3 and parts_lower[-3:-1] == ["plugin", "installed"]:
        return True
    parent = pkg_dir.parent
    if (
        (parent / ".git").exists()
        or (parent / "scripts" / "package_plugin.py").is_file()
        or (parent / "tests").is_dir()
    ):
        return False
    return True


def get_data_dir(package_dir: Path | None = None) -> Path:
    """Return the writable directory for plugin-managed binaries and models.

    Precedence:
    1. ``AUDIOMUSE_VULKAN_DATA_DIR`` environment override.
    2. ``<plugin_dir>/data`` when running inside a writable installed plugin
       directory (e.g. ``/app/plugin/installed/vulkan_backend/data``).
    3. ``$XDG_DATA_HOME/audiomuse-vulkan-backend`` if ``XDG_DATA_HOME`` is set.
    4. ``~/.local/share/audiomuse-vulkan-backend``.
    """
    override = os.environ.get("AUDIOMUSE_VULKAN_DATA_DIR")
    if override:
        return Path(override).expanduser()

    pkg_dir = package_dir or Path(__file__).resolve().parent
    if _is_installed_plugin_dir(pkg_dir) and _is_writable_dir(pkg_dir / "data"):
        return pkg_dir / "data"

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
    if managed.is_file() and managed.stat().st_size > 0:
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


def read_cpu_flags(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> set[str]:
    """Read Linux CPU feature flags from ``/proc/cpuinfo``."""
    try:
        text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()

    for line in text.splitlines():
        if line.lower().startswith("flags"):
            _, _, rhs = line.partition(":")
            return set(rhs.strip().lower().split())
    return set()


def select_whisper_asset_candidates(
    machine: str | None = None,
    cpu_flags: set[str] | None = None,
) -> list[str]:
    """Return ordered ``whisper-cli`` release asset names for this host.

    On x86_64, always appends ``whisper-cli-linux-x86_64-universal`` as the
    final fallback so older or unusual CPUs still get a working binary.
    """
    arch = (machine or platform.machine()).strip().lower()
    if arch in {"aarch64", "arm64"}:
        return [ASSET_AARCH64]

    if arch in {"x86_64", "amd64"}:
        flags = read_cpu_flags() if cpu_flags is None else {f.lower() for f in cpu_flags}
        if {"avx2", "fma", "f16c"}.issubset(flags):
            return [ASSET_X86_64, ASSET_X86_64_NOAVX2, ASSET_X86_64_UNIVERSAL]
        if "sse4_2" in flags:
            return [ASSET_X86_64_NOAVX2, ASSET_X86_64_UNIVERSAL]
        return [ASSET_X86_64_UNIVERSAL]

    return [ASSET_X86_64_UNIVERSAL]


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard ``sha256sum`` output into ``{filename: hex_digest}``."""
    checksums: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        name = parts[-1].lstrip("*")
        checksums[name] = digest
    return checksums


def fetch_release_checksums(release_base_url: str, timeout: int = 30) -> dict[str, str]:
    """Fetch and parse ``SHA256SUMS.txt`` from the release base URL."""
    sums_url = f"{release_base_url.rstrip('/')}/SHA256SUMS.txt"
    req = urllib.request.Request(sums_url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return parse_sha256sums(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        logger.debug("Could not fetch %s; continuing without release checksum manifest.", sums_url)
        return {}


def download_file_atomic(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    timeout: int = 300,
    executable: bool = False,
) -> Path:
    """Download ``url`` to ``dest`` via a unique temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.part")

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

        if executable:
            tmp_path.chmod(tmp_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        tmp_path.replace(dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _resolve_existing_binary(candidate: str) -> Path | None:
    """Return a Path if ``candidate`` resolves on PATH or is a non-empty file."""
    resolved = shutil.which(candidate)
    if resolved:
        return Path(resolved)
    path = Path(candidate)
    if path.is_file() and path.stat().st_size > 0:
        return path
    return None


def ensure_whisper_model(
    model_path: Path | None = None,
    model_url: str | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Ensure the GGML Whisper model exists locally, downloading it if missing."""
    target = model_path or default_model_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    with _MODEL_LOCK:
        if target.is_file() and target.stat().st_size > 0:
            return target

        url = model_url or os.environ.get("AUDIOMUSE_WHISPER_MODEL_URL", DEFAULT_WHISPER_MODEL_URL)
        sha = expected_sha256 or os.environ.get("AUDIOMUSE_WHISPER_MODEL_SHA256")
        logger.info("Downloading Whisper GGML model from %s -> %s", url, target)
        return download_file_atomic(url, target, expected_sha256=sha)


def ensure_whisper_binary(
    binary_url: str | None = None,
    release_base_url: str | None = None,
) -> Path | None:
    """Download a prebuilt static Vulkan ``whisper-cli`` binary if missing."""
    existing = _resolve_existing_binary(default_whisper_bin())
    if existing is not None:
        return existing

    with _BINARY_LOCK:
        existing = _resolve_existing_binary(default_whisper_bin())
        if existing is not None:
            return existing

        dest = get_data_dir() / "bin" / "whisper-cli"
        if dest.is_file() and dest.stat().st_size > 0:
            return dest

        explicit_url = binary_url or os.environ.get("AUDIOMUSE_WHISPER_BINARY_URL")
        explicit_sha = os.environ.get("AUDIOMUSE_WHISPER_BINARY_SHA256")

        if explicit_url:
            logger.info("Downloading whisper-cli binary from %s -> %s", explicit_url, dest)
            download_file_atomic(
                explicit_url,
                dest,
                expected_sha256=explicit_sha,
                executable=True,
            )
            return dest

        base_url = (
            release_base_url
            or os.environ.get("AUDIOMUSE_WHISPER_RELEASE_BASE_URL", DEFAULT_RELEASE_BASE_URL)
        ).rstrip("/")
        checksums = fetch_release_checksums(base_url)
        candidates = select_whisper_asset_candidates()

        last_error: Exception | None = None
        for asset in candidates:
            url = f"{base_url}/{asset}"
            sha = explicit_sha or checksums.get(asset)
            try:
                logger.info("Downloading %s from %s -> %s", asset, url, dest)
                download_file_atomic(url, dest, expected_sha256=sha, executable=True)
                return dest
            except Exception as exc:
                last_error = exc
                logger.warning("Failed to download %s (%s); trying next fallback.", asset, exc)

        if last_error is not None:
            raise last_error
        return None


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
