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

    def test_select_whisper_asset_candidates(self) -> None:
        self.assertEqual(
            bootstrap.select_whisper_asset_candidates("aarch64", set()),
            [bootstrap.ASSET_AARCH64],
        )
        self.assertEqual(
            bootstrap.select_whisper_asset_candidates("x86_64", {"avx2", "fma", "f16c", "sse4_2"}),
            [
                bootstrap.ASSET_X86_64,
                bootstrap.ASSET_X86_64_NOAVX2,
                bootstrap.ASSET_X86_64_UNIVERSAL,
            ],
        )
        self.assertEqual(
            bootstrap.select_whisper_asset_candidates("x86_64", {"sse4_2"}),
            [bootstrap.ASSET_X86_64_NOAVX2, bootstrap.ASSET_X86_64_UNIVERSAL],
        )
        self.assertEqual(
            bootstrap.select_whisper_asset_candidates("x86_64", {"sse2"}),
            [bootstrap.ASSET_X86_64_UNIVERSAL],
        )

    def test_parse_sha256sums(self) -> None:
        raw = (
            "aaaa1111  whisper-cli-linux-x86_64\n"
            "bbbb2222 *whisper-cli-linux-x86_64-universal\n"
            "# comment\n"
        )
        self.assertEqual(
            bootstrap.parse_sha256sums(raw),
            {
                "whisper-cli-linux-x86_64": "aaaa1111",
                "whisper-cli-linux-x86_64-universal": "bbbb2222",
            },
        )

    def test_ensure_whisper_binary_falls_back_to_universal(self) -> None:
        universal_bytes = b"ELF-universal-stub"
        universal_sha = hashlib.sha256(universal_bytes).hexdigest()
        sums = f"{universal_sha}  {bootstrap.ASSET_X86_64_UNIVERSAL}\n".encode()

        def fake_urlopen(req: object, timeout: int = 30) -> _FakeResponse:
            url = getattr(req, "full_url", str(req))
            if url.endswith("SHA256SUMS.txt"):
                return _FakeResponse(sums)
            if url.endswith(bootstrap.ASSET_X86_64_UNIVERSAL):
                return _FakeResponse(universal_bytes)
            raise OSError("404 not found")

        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"AUDIOMUSE_VULKAN_DATA_DIR": tmpdir}
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch("vulkan_backend.bootstrap.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.bootstrap.select_whisper_asset_candidates",
                    return_value=[bootstrap.ASSET_X86_64, bootstrap.ASSET_X86_64_UNIVERSAL],
                ),
                mock.patch("vulkan_backend.bootstrap.urllib.request.urlopen", side_effect=fake_urlopen),
            ):
                bin_path = bootstrap.ensure_whisper_binary(
                    release_base_url="https://example.com/releases/v0.3.0"
                )
            self.assertIsNotNone(bin_path)
            assert bin_path is not None
            self.assertEqual(bin_path.read_bytes(), universal_bytes)
            self.assertTrue(os.access(bin_path, os.X_OK))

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
