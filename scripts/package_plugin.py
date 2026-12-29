#!/usr/bin/env python3
"""Package the plugin source into a code-only zip for AudioMuse-AI catalog install.

Per AudioMuse-AI docs/PLUGIN.md, ``plugin.json`` stays outside the zip archive.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"


def get_version() -> str:
    manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    return str(manifest["versions"][0]["version"])


def build_zip() -> Path:
    version = get_version()
    archive_name = f"vulkan_backend-{version}.zip"
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DIST_DIR / archive_name
    package_dir = ROOT / "vulkan_backend"

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(package_dir.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            rel = file_path.relative_to(package_dir)
            info = zipfile.ZipInfo(str(rel), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, file_path.read_bytes())

    payload = archive_path.read_bytes()
    md5_digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    sha256_digest = hashlib.sha256(payload).hexdigest()
    print(f"Built {archive_path} (md5={md5_digest}, sha256={sha256_digest})")
    return archive_path


if __name__ == "__main__":
    build_zip()
