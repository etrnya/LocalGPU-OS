# ⚡ LocalGPU-OS

> **AIモデル・アプリケーション非依存のローカル計算リソース調停レイヤー**  
> 独立した `.venv` Worker、3層 `VRAM-Gate` 調停、4状態サーマルガード、フェイルセーフ設計により、複数のローカルAIワークロードで1枚のGPUを安全に共有します（**クラウドAPI課金ゼロ・ローカル優先**）。

🌐 **言語 / Languages**: [繁體中文](README.md) | [English](README_EN.md) | [简体中文](README_ZH_CN.md) | **日本語**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PRD](https://img.shields.io/badge/PRD-v1.1.2_Frozen-brightgreen.svg)](PRD.md)

---

## 🎯 主な特長

- **3層 `VRAM-Gate` リソース調停**：プロセス間排他ロック (`RegistryLock`)・外部GPU監視・重複控除を防ぐ動的アドミッション計算 (`VRAM_admission = max(0, VRAM_free,observed - VRAM_safety - VRAM_pending)`)。
- **`GPU_ENCODE` (NVENC) の独立分離**：`GPU_COMPUTE` と切り離された NVENC セッション管理により、動画エンコードとAI推論の安全な並行実行に対応。
- **4状態サーマルガード＆フェイルセーフ**：異常検知時は GPU タスクを Fail-Closed で拒否し、CPU タスクは安全にフォールバック。
- **依存ゼロの Core OS**：Python 3.10+ 標準ライブラリのみで CLI (`lgpu`)、Python SDK、ローカル安全 HTTP API (`lgpu serve`)、JSON-RPC 2.0 MCP Stdio サーバー (`lgpu mcp`) を提供。

## 🏗️ 公式隔離 Worker 一覧

- `ocr_pdf` (M1-D / M2-A): PyMuPDF + RapidOCR (CUDA/CPU) + ローカル品質トリアージ
- `text_embedding` (M2-B): PyTorch不要の ONNX Runtime GPU `BAAI/bge-m3` ベクトル化
- `local_llm` (M3-A): ループバック限定 SSRF 防止付きローカル LLM バッチ推論 (Ollama / OpenAI互換)
- `video_nvenc` (M3-B): FFmpeg NVENC (`h264`/`hevc`/`av1`) ハードウェア動画エンコード (`GPU_ENCODE`)
- `speech_asr` (M3-C): FFmpeg 16kHz PCM + `faster-whisper` オフライン音声文字起こし (JSON/SRT/MD 原子出力)

## 🚀 クイックスタート

```powershell
git clone https://github.com/etrnya/LocalGPU-OS.git
cd LocalGPU-OS
$env:PYTHONPATH="$PWD\src"

python -m localgpu_os.presentation.cli doctor --json
python -m localgpu_os.presentation.cli status --json
python -m localgpu_os.presentation.cli mcp --allowed-root .\inputs
python -m unittest discover -s tests -v
```

## ⚖️ ライセンス

[Apache License 2.0](LICENSE)（サードパーティ表記は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照）。  
Copyright © 2026 **etrnya**.
