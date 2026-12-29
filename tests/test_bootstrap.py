from __future__ import annotations

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vulkan_backend import bootstrap


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class TestBootstrap(unittest.TestCase):
    def test_download_file_atomic_verifies_sha256(self) -> None:
        data = b"whisper-ggml-stub"
        expected = hashlib.sha256(data).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "models" / "ggml-base.bin"
            with mock.patch(
                "vulkan_backend.bootstrap.urllib.request.urlopen",
                return_value=_FakeResponse(data),
            ):
                out = bootstrap.download_file_atomic(
                    "https://example.com/ggml-base.bin",
                    dest,
                    expected_sha256=expected,
                )
            self.assertEqual(out.read_bytes(), data)
            self.assertFalse(dest.with_name(f"{dest.name}.part").exists())

    def test_download_file_atomic_cleans_part_on_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "models" / "ggml-base.bin"
            with (
                mock.patch(
                    "vulkan_backend.bootstrap.urllib.request.urlopen",
                    return_value=_FakeResponse(b"bad-data"),
                ),
                self.assertRaises(ValueError),
            ):
                bootstrap.download_file_atomic(
                    "https://example.com/ggml-base.bin",
                    dest,
                    expected_sha256="0" * 64,
                )
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(f"{dest.name}.part").exists())

    def test_run_install_bootstrap_creates_dir_and_skips_download_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "AUDIOMUSE_VULKAN_DATA_DIR": tmpdir,
                "AUDIOMUSE_VULKAN_AUTO_DOWNLOAD": "false",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                summary = bootstrap.run_install_bootstrap()
            self.assertEqual(summary["data_dir"], tmpdir)
            self.assertFalse(summary["whisper_model_ready"])
            self.assertFalse(summary["whisper_bin_ready"])


if __name__ == "__main__":
    unittest.main()
