# AudioMuse-AI Vulkan Backend Plugin

An [AudioMuse-AI](https://github.com/NeptuneHub/AudioMuse-AI) worker plugin (and self-hosted plugin repository) that enables Vulkan GPU acceleration across Intel, AMD, and NVIDIA hardware for:

1. **ONNX audio analysis** (`MusiCNN`, `DCLAP`, `neural_fingerprint.onnx`) via ONNX Runtime's **WebGPU Execution Provider** (Dawn's native Vulkan backend on Linux).
2. **Whisper lyrics ASR** via **`whisper.cpp`** (`whisper-cli` compiled with `-DGGML_VULKAN=1`), bypassing AudioMuse-AI's PyTorch/TorchAudio lyrics pipeline (which requires AVX2 and does not run on `-noavx2` images).

Clustering remains on CPU (`kmeans` recommended) to keep the plugin small and avoid reimplementing RAPIDS cuML on Vulkan.

## Install from the AudioMuse-AI WebUI

1. Open AudioMuse-AI as an admin and navigate to **Plugins → Repositories**.
2. Add this repository catalog URL:
   ```text
   https://raw.githubusercontent.com/braccae/audiomuse-vulkan-plugin/main/manifest.json
   ```
3. Switch to **Plugins → Catalog**, locate **Vulkan Backend**, and click **Install**.
4. Apply the restart when prompted (only the `worker` container downloads and loads the plugin).

## Files

- `plugin.json` — AudioMuse-AI plugin metadata (targets `worker` only) pointing to the release zip `sourceUrl`.
- `manifest.json` — Plugin catalog manifest consumed by AudioMuse-AI's **Plugins → Repositories** tab.
- `vulkan_backend/__init__.py` — Fast `register(ctx)` entrypoint hooking `register_onnx_provider` and `register_analysis_provider("asr", ...)`.
- `vulkan_backend/onnx_ep.py` — `onnxruntime-ep-webgpu` registration helper, `PREFER_GPU` `SessionOptions` builder, and `SerializedVulkanRunner`.
- `vulkan_backend/whisper_vulkan.py` — `whisper-cli` Vulkan subprocess wrapper with `ffmpeg` 16 kHz mono WAV conversion.
- `docker/Dockerfile.worker-vulkan` — Reference worker container image installing Mesa Vulkan drivers, `onnxruntime-ep-webgpu`, and `whisper-cli`.
- `scripts/package_plugin.py` — Builds a code-only `.zip` archive (excluding `plugin.json` inside the zip, per `docs/PLUGIN.md`).

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `AUDIOMUSE_VULKAN_ONNX` | `true` | Enable WebGPU/Vulkan ONNX EP registration |
| `AUDIOMUSE_VULKAN_EP_POSITION` | `before_cpu` | Position passed to `ctx.register_onnx_provider` (`before_cpu` or `before_cuda`) |
| `AUDIOMUSE_VULKAN_WHISPER` | `true` | Enable `whisper.cpp` Vulkan ASR replacement |
| `AUDIOMUSE_WHISPER_BIN` | *(auto-downloaded)* | Path to `whisper-cli` binary (defaults to `<data_dir>/bin/whisper-cli`, lazily downloaded if missing) |
| `AUDIOMUSE_WHISPER_MODEL_PATH` | *(auto-downloaded)* | Path to GGML model file (defaults to `<data_dir>/models/ggml-base.bin`, lazily downloaded if missing) |
| `AUDIOMUSE_VULKAN_DATA_DIR` | `<plugin_dir>/data` | Override directory for managed `whisper-cli` binary and GGML model (defaults to `<plugin_dir>/data` on persistent plugin volumes) |
| `AUDIOMUSE_VULKAN_AUTO_DOWNLOAD` | `true` | Auto-download missing `whisper-cli` binary and GGML model on install or first transcription |
| `AUDIOMUSE_WHISPER_LANGUAGE` | `auto` | Language code passed to `whisper-cli -l` |
| `AUDIOMUSE_WHISPER_THREADS` | `4` | CPU thread count for audio prep / fallback |
| `AUDIOMUSE_WHISPER_TIMEOUT` | `600` | Subprocess timeout in seconds |
| `AUDIOMUSE_WHISPER_NO_GPU` | `false` | Pass `-ng` to disable Vulkan GPU in `whisper-cli` |

## Worker Container Pass-Through

Pass the DRI render node into the worker container (Docker or Podman):

```bash
--device /dev/dri
```

On older pre-AVX2 CPUs, build `docker/Dockerfile.worker-vulkan` with:

```bash
docker build \
  --build-arg AUDIOMUSE_BASE_IMAGE=ghcr.io/neptunehub/audiomuse-ai:latest-noavx2 \
  -f docker/Dockerfile.worker-vulkan \
  -t audiomuse-ai-worker:vulkan .
```

## Known Runtime Caveats

- **Silent CPU fallback on WebGPU plugin EP:** Passing `providers=["WebGpuExecutionProvider", "CPUExecutionProvider"]` by string name alone can silently fall back to CPU with `onnxruntime-ep-webgpu`. Use `build_webgpu_session_options(prefer_gpu=True)` (`OrtExecutionProviderDevicePolicy.PREFER_GPU`) where sessions are constructed directly.
- **Concurrent multi-session Vulkan bug:** `microsoft/onnxruntime#32561` tracks a segfault on concurrent `InferenceSession.run()` calls across two sessions on Linux Vulkan. `SerializedVulkanRunner` provides a process-wide mutex wrapper.
- **ORT 1.28 `GemmTransposeFusion` bug on `musicnn_prediction.onnx`:** On ORT 1.28 with `WebGpuExecutionProvider`, layout transformation inserts identity `Transpose(perm=[0, 1])` nodes around 2D `BatchNormalization`, and `GemmTransposeFusion` erroneously sets `transA=1` on the downstream `Gemm` node (`INVALID_ARGUMENT: Inner dimensions of A and B must match`). The plugin disables `GemmTransposeFusion` via `optimization.disable_specified_optimizers` on WebGPU sessions while preserving all other graph optimizations.
- **Large libraries (100k+ tracks):** Set `PER_SONG_MODEL_RELOAD=false` on workers with enough RAM, raise PostgreSQL `max_connections` if scaling workers, and consider disabling `neural_fingerprint.onnx` on the initial pass if you want to defer Search-by-Recording indexing.

## Development & Tests

```bash
python3 -m unittest discover -s tests -v
python3 scripts/package_plugin.py
```

## License

AGPL-3.0-or-later (required for AudioMuse-AI community plugin catalog compatibility).
