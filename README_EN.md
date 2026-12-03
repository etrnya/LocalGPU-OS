# ⚡ LocalGPU-OS

> **Model- and Application-Agnostic Local Compute Resource Arbitration Layer**  
> Safely share a single local GPU across multiple AI workloads with isolated `.venv` workers, three-layer `VRAM-Gate` arbitration, thermal protection, and fail-safe execution — **zero cloud API fees, local-first by default**.

🌐 **Languages**: [繁體中文](README.md) | **English** | [简体中文](README_ZH_CN.md) | [日本語](README_JA.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PRD](https://img.shields.io/badge/PRD-v1.1.2_Frozen-brightgreen.svg)](PRD.md)
[![Release](https://img.shields.io/badge/Milestone-M1~M4_Complete-success.svg)](#milestones--architecture)

---

## 🎯 Core Positioning

`LocalGPU-OS` is a lightweight, zero-heavy-dependency local resource arbitration layer built for workstations and laptop GPUs (verified live on NVIDIA RTX 4060 Laptop 8GB, compatible with 6GB–24GB+ NVIDIA GPUs and `CPU_INT8` fallback).

It focuses on four core responsibilities:
1. **Hardware Fact Discovery** (`HardwareProfile` & fresh monotonic `HardwareSnapshot`).
2. **Real-Time Resource Visibility** (tracks both managed leases and external unmanaged GPU processes without double-subtracting VRAM).
3. **Safe Admission & Scheduling** (Three-Layer `VRAM-Gate`, decoupled `GPU_COMPUTE` vs `GPU_ENCODE` NVENC sessions, 4-state `ThermalGuard`, Fail-Closed safety).
4. **Reliable Isolated Worker Lifecycle** (strict per-worker `.venv`, Worker Manifest Contract v1.0, 7-step cooperative cancellation, secure loopback HTTP API, and zero-dependency MCP Stdio Server).

---

## 🏗️ Milestones & Architecture

- **M0 (Frozen)**: [PRD.md](PRD.md) `v1.1.2`, [GLOSSARY.md](GLOSSARY.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **M1-A ~ M1-D**: Hardware Foundation (`lgpu doctor`), Three-Layer `VRAM-Gate` (`lgpu status`), Worker Runtime (`lgpu run` + Python SDK), and offline `ocr_pdf` Worker (PyMuPDF + RapidOCR CUDA/CPU).
- **M2-A ~ M2-C**: Local Quality Triage (`ocr_pdf`), zero-PyTorch ONNX GPU `text_embedding` Worker (`BAAI/bge-m3`, `ZeroRAG`-compatible `Float32` binary output), and loopback-only Secure HTTP API (`lgpu serve`).
- **M3-A ~ M3-C**:
  - `local_llm`: Offline loopback-only LLM batch worker (Ollama / OpenAI-compatible, strict SSRF allowlist).
  - `video_nvenc`: Activates Core OS `GPU_ENCODE` (decoupled from `GPU_COMPUTE`) with FFmpeg NVENC (`h264_nvenc` / `hevc_nvenc` / `av1_nvenc`, verified live on RTX 4060).
  - `speech_asr`: Offline speech transcription worker (FFmpeg 16kHz mono PCM + `faster-whisper`, 4-track atomic output: JSON/SRT/MD/metadata).
- **M4-A ~ M4-B**: Zero-dependency JSON-RPC 2.0 MCP Stdio Server (`lgpu mcp`, 6 tools, 0-Byte stdout purity) and multilingual documentation.

---

## 🚀 Quick Start

```powershell
git clone https://github.com/etrnya/LocalGPU-OS.git
cd LocalGPU-OS

$env:PYTHONPATH="$PWD\src"

# 1. Inspect hardware & live VRAM-Gate status
python -m localgpu_os.presentation.cli doctor --json
python -m localgpu_os.presentation.cli status --json

# 2. Start local secure HTTP API (127.0.0.1 + Bearer Token)
python -m localgpu_os.presentation.cli serve --port 8765 --allowed-root .\inputs

# 3. Start zero-dependency MCP Stdio Server
python -m localgpu_os.presentation.cli mcp --allowed-root .\inputs

# 4. Run full test suite (M1-A ~ M4-A)
python -m unittest discover -s tests -v
```

---

## ⚖️ License

Licensed under the [Apache License 2.0](LICENSE). Third-party notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).  
Copyright © 2026 **etrnya**.
