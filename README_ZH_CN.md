# ⚡ LocalGPU-OS

> **与 AI 模型及应用程序无关的本地计算资源仲裁层**  
> 统一管理 GPU 显存、隔离执行环境与硬件温控安全，让多个 AI 应用安全共享同一张本地显卡——**零云端 API 费用、默认本地离线运行**。

🌐 **语言 / Languages**: [繁體中文](README.md) | [English](README_EN.md) | **简体中文** | [日本語](README_JA.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PRD](https://img.shields.io/badge/PRD-v1.1.2_Frozen-brightgreen.svg)](PRD.md)

---

## 🎯 核心能力

- **三层 `VRAM-Gate` 仲裁**：跨进程原子租约锁 (`RegistryLock`) + 外部 GPU 显存实时观测 + 不重复扣减的动态准入公式 (`VRAM_admission = max(0, VRAM_free,observed - VRAM_safety - VRAM_pending)`)。
- **`GPU_ENCODE` (NVENC) 独立解耦**：支持硬件视频转码与 `GPU_COMPUTE` 推理任务在同一张显卡上安全并发。
- **四态温控与失效安全 (`Fail-Safe`)**：GPU 探测异常或传感器降级时严格 Fail-Closed，纯 CPU 任务可安全降级运行。
- **零重型依赖 Core OS**：核心底座仅使用 Python 3.10+ 标准库，内置 CLI (`lgpu`)、Python SDK、本地安全 HTTP API (`lgpu serve`) 与零依赖 MCP Stdio Server (`lgpu mcp`)。

## 🏗️ 已完成官方隔离 Workers

| Worker ID | 里程碑 | 核心能力 | 依赖策略 |
| :--- | :---: | :--- | :--- |
| `ocr_pdf` | M1-D / M2-A | PyMuPDF 原生抽取 + RapidOCR CUDA/CPU + 本地质量分诊 | 隔离 `.venv` |
| `text_embedding` | M2-B | 纯 ONNX Runtime GPU `BAAI/bge-m3` 离线向量化（零 PyTorch） | 隔离 `.venv` |
| `local_llm` | M3-A | 严格回环白名单本地 LLM 批量推理（Ollama / OpenAI-Compat） | 纯标准库 |
| `video_nvenc` | M3-B | FFmpeg NVENC (`h264`/`hevc`/`av1`) 硬件转码 (`GPU_ENCODE`) | 纯标准库 + `ffmpeg` |
| `speech_asr` | M3-C | FFmpeg 16kHz PCM + `faster-whisper` 四轨原子输出离线语音转写 | 隔离 `.venv` + `ffmpeg` |

## 🚀 快速开始

```powershell
git clone https://github.com/etrnya/LocalGPU-OS.git
cd LocalGPU-OS
$env:PYTHONPATH="$PWD\src"

python -m localgpu_os.presentation.cli doctor --json
python -m localgpu_os.presentation.cli status --json
python -m localgpu_os.presentation.cli mcp --allowed-root .\inputs
python -m unittest discover -s tests -v
```

## ⚖️ 开源协议

采用 [Apache License 2.0](LICENSE) 许可协议，第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。  
Copyright © 2026 **etrnya**.
