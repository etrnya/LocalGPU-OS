# M3-C Engineering Specification: Offline Speech ASR Worker (`speech_asr`)

- **Milestone**: `M3-C`
- **Status**: Implemented
- **Owner**: `etrnya`
- **Network Policy**: `RUNTIME_OFFLINE` (`local_files_only=True` enforced for HuggingFace/CTranslate2 models)
- **Resource Reservation**: `GPU_COMPUTE: 1 slot` + `GPU_MEMORY: 2560 MiB` (supports `CPU_INT8` fallback)

---

## 1. Architecture & Pitfall Mitigations

1. **FFmpeg 16kHz Mono PCM Pre-decode (Bypasses PyAV)**:
   - All input audio/video files (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.mp4`, `.mkv`) are decoded via local `ffmpeg` (`shell=False`) into 16kHz mono PCM WAV inside `ctx.temp_dir`, completely avoiding PyAV compatibility issues.
2. **Windows CUDA DLL Auto-Registration**:
   - When `faster-whisper` runs on Windows CUDA, automatically registers `site-packages/nvidia/*/bin` via `os.add_dll_directory()` before initializing CTranslate2.
3. **Strict Offline Execution**:
   - Model loading passes `local_files_only=True` so runtime execution never triggers silent network downloads.
4. **Cooperative 7-Step Cancellation**:
   - Polls `ctx.check_cancelled()` between files and between decoded ASR segments; preserves any previously committed output directory on cancellation.
5. **Four-Track Atomic Output (`.staging -> .old -> commit`)**:
   - `transcript.json`: Structured segments, detected language, audio duration, RTF, `cuda_verified`.
   - `transcript.srt`: Standard SubRip subtitle file.
   - `transcript.md`: Human- and AI-readable Markdown with YAML frontmatter.
   - `metadata.json`: Worker version, backend, model, SHA-256 hashes of all output artifacts.
