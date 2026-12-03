# M3-B Engineering Specification: NVENC Hardware Video Encode Worker (`video_nvenc`)

- **Milestone**: `M3-B`
- **Status**: Implemented
- **Owner**: `etrnya`
- **Network Policy**: `RUNTIME_OFFLINE`
- **Resource Class Enabled**: `ResourceClass.GPU_ENCODE` (decoupled from `GPU_COMPUTE` in `VramGate` / `compatibility.py`)

---

## 1. Core OS `GPU_ENCODE` Activation

Starting in M3-B, `VramGate._resolve_capacity(profile)` enables `gpu_encode_sessions = 2` whenever `HardwareProfile.nvenc_supported is True` (and keeps `0` / `HARDWARE_UNVERIFIED` Fail-Closed when NVENC is unsupported or unknown).

- **Decoupled from `GPU_COMPUTE`**: An active `GPU_COMPUTE` lease (e.g., `ocr_pdf`, `text_embedding`, `local_llm`) does **not** block a `GPU_ENCODE` lease as long as `VRAM_admission` and `ThermalGuard` permit admission.
- **Session Exhaustion**: Exceeding `gpu_encode_sessions` returns `ErrorCode.VRAM_LOCK_TIMEOUT`.

---

## 2. Worker Architecture (`workers/video_nvenc/`)

- **Zero Heavy Python Dependencies**: Pure Python 3.10+ standard library invoking local `ffmpeg` via `subprocess.Popen` list arguments (`shell=False`).
- **Real Encoder Verification**: Probes `ffmpeg -hide_banner -encoders` before encoding and honestly reports `encoder_used` and `nvenc_verified: bool`.
- **Supported Codecs**:
  - `h264`: `h264_nvenc` (CUDA) / `libx264` (`cpu_int8` fallback)
  - `hevc`: `hevc_nvenc` (CUDA) / `libx265` (`cpu_int8` fallback)
  - `av1`: `av1_nvenc` (CUDA) / `libsvtav1` (`cpu_int8` fallback)
- **Cooperative 7-Step Cancellation**: Polls `ctx.check_cancelled()` while `ffmpeg` runs; terminates child `ffmpeg` process immediately on cancel and preserves any previously committed output directory.
- **Atomic Output**: `.staging -> .old -> commit` containing transcoded `.mp4` files, `manifest.json`, and `metadata.json` with SHA-256 hashes and compression stats.
