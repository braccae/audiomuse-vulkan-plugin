#!/usr/bin/env python3
"""Package the plugin source into a code-only zip for AudioMuse-AI catalog install.

Per AudioMuse-AI docs/PLUGIN.md, ``plugin.json`` stays outside the zip archive.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
ARCHIVE_NAME = "vulkan_backend-0.1.0.zip"


def build_zip() -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DIST_DIR / ARCHIVE_NAME
    package_dir = ROOT / "vulkan_backend"

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(package_dir.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            rel = file_path.relative_to(package_dir)
            zf.write(file_path, arcname=str(rel))

    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    print(f"Built {archive_path} (sha256={digest})")
    return archive_path


if __name__ == "__main__":
    build_zip()
