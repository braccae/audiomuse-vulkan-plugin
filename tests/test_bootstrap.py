from __future__ import annotations

import hashlib
import io
import os
import stat
import tempfile
import threading
import time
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
            self.assertEqual(list(dest.parent.glob("*.part")), [])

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
            self.assertEqual(list(dest.parent.glob("*.part")), [])

    def test_get_data_dir_uses_persistent_installed_plugin_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            installed_pkg = Path(tmpdir) / "app" / "plugin" / "installed" / "vulkan_backend"
            installed_pkg.mkdir(parents=True)
            env = {
                "AUDIOMUSE_VULKAN_DATA_DIR": "",
                "XDG_DATA_HOME": str(Path(tmpdir) / "xdg"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                resolved = bootstrap.get_data_dir(package_dir=installed_pkg)
            self.assertEqual(resolved, installed_pkg / "data")

    def test_get_data_dir_env_override_takes_precedence_over_installed_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            installed_pkg = Path(tmpdir) / "app" / "plugin" / "installed" / "vulkan_backend"
            installed_pkg.mkdir(parents=True)
            override_dir = Path(tmpdir) / "custom-data"
            env = {"AUDIOMUSE_VULKAN_DATA_DIR": str(override_dir)}
            with mock.patch.dict(os.environ, env, clear=False):
                resolved = bootstrap.get_data_dir(package_dir=installed_pkg)
            self.assertEqual(resolved, override_dir)

    def test_get_data_dir_falls_back_to_xdg_for_source_checkout_and_readonly_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            xdg_dir = Path(tmpdir) / "xdg"
            env = {
                "AUDIOMUSE_VULKAN_DATA_DIR": "",
                "XDG_DATA_HOME": str(xdg_dir),
            }
            # 1) Source checkout falls back to XDG_DATA_HOME.
            with mock.patch.dict(os.environ, env, clear=False):
                resolved_repo = bootstrap.get_data_dir()
            self.assertEqual(resolved_repo, xdg_dir / "audiomuse-vulkan-backend")

            # 2) Read-only installed plugin directory falls back to XDG_DATA_HOME.
            ro_pkg = Path(tmpdir) / "app" / "plugin" / "installed" / "vulkan_backend"
            ro_pkg.mkdir(parents=True)
            ro_pkg.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                with mock.patch.dict(os.environ, env, clear=False):
                    resolved_ro = bootstrap.get_data_dir(package_dir=ro_pkg)
                if os.geteuid() != 0:
                    self.assertEqual(resolved_ro, xdg_dir / "audiomuse-vulkan-backend")
            finally:
                ro_pkg.chmod(stat.S_IRWXU)

    def test_ensure_whisper_binary_and_model_thread_safe_single_download(self) -> None:
        bin_bytes = b"ELF-vulkan-whisper-cli"
        bin_sha = hashlib.sha256(bin_bytes).hexdigest()
        model_bytes = b"GGML-base-model-stub"
        sums = f"{bin_sha}  {bootstrap.ASSET_X86_64}\n".encode()
        bin_downloads = 0
        model_downloads = 0
        counter_lock = threading.Lock()

        def fake_urlopen(req: object, timeout: int = 30) -> _FakeResponse:
            nonlocal bin_downloads, model_downloads
            url = getattr(req, "full_url", str(req))
            if url.endswith("SHA256SUMS.txt"):
                return _FakeResponse(sums)
            if url.endswith(bootstrap.ASSET_X86_64):
                time.sleep(0.05)
                with counter_lock:
                    bin_downloads += 1
                return _FakeResponse(bin_bytes)
            if url.endswith("ggml-base.bin"):
                time.sleep(0.05)
                with counter_lock:
                    model_downloads += 1
                return _FakeResponse(model_bytes)
            raise OSError(f"unexpected url: {url}")

        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "AUDIOMUSE_VULKAN_DATA_DIR": tmpdir,
                "AUDIOMUSE_WHISPER_BIN": "",
                "AUDIOMUSE_WHISPER_MODEL_PATH": "",
            }
            bin_results: list[Path | None] = []
            model_results: list[Path] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def worker() -> None:
                try:
                    barrier.wait()
                    bin_results.append(
                        bootstrap.ensure_whisper_binary(
                            release_base_url="https://example.com/releases/v0.4.2"
                        )
                    )
                    model_results.append(bootstrap.ensure_whisper_model())
                except BaseException as exc:
                    errors.append(exc)

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch("vulkan_backend.bootstrap.shutil.which", return_value=None),
                mock.patch(
                    "vulkan_backend.bootstrap.select_whisper_asset_candidates",
                    return_value=[bootstrap.ASSET_X86_64],
                ),
                mock.patch("vulkan_backend.bootstrap.urllib.request.urlopen", side_effect=fake_urlopen),
            ):
                threads = [threading.Thread(target=worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(bin_downloads, 1)
            self.assertEqual(model_downloads, 1)
            expected_bin = Path(tmpdir) / "bin" / "whisper-cli"
            expected_model = Path(tmpdir) / "models" / "ggml-base.bin"
            self.assertEqual(bin_results, [expected_bin] * 4)
            self.assertEqual(model_results, [expected_model] * 4)
            self.assertTrue(os.access(expected_bin, os.X_OK))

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
