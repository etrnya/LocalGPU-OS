# ⚡ LocalGPU-OS

> **與 AI 模型及應用程式無關的本機運算資源仲裁層**  
> 負責管理 GPU 資源、工作負載、隔離執行環境與硬體安全，讓多個 AI 應用程式安全共享同一張本機顯卡——**零雲端 API 使用費、無強制訂閱費、預設本機運算**。

🌐 **語言 / Languages**: **繁體中文** | [English](README_EN.md) | [简体中文](README_ZH_CN.md) | [日本語](README_JA.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/etrnya/LocalGPU-OS/actions/workflows/ci.yml/badge.svg)](https://github.com/etrnya/LocalGPU-OS/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PRD](https://img.shields.io/badge/PRD-v1.1.2_Frozen-brightgreen.svg)](PRD.md)
[![Release](https://img.shields.io/badge/Milestone-M1~M5_Complete-success.svg)](#%EF%B8%8F-系統架構與分期路線)

---

## 🎯 核心定位

`LocalGPU-OS` 不是把所有 AI 工具硬塞在一起的龐大平台，而是專為個人工作站與筆電獨顯（如 8GB RTX 4060 Laptop，亦相容 6GB～24GB+ 各級 NVIDIA 顯卡與 CPU 降級）打造的**底層本機運算資源仲裁層**。

它只專注做好四件事：
1. **知道本機有什麼硬體**（硬體能力探測 `HardwareProfile`）。
2. **知道目前還有多少可用資源**（同時感知受控 Worker 與外部非受控程序的 VRAM 佔用）。
3. **安全地安排工作**（三層 `VRAM-Gate` 仲裁、`GPU_COMPUTE` 與 `GPU_ENCODE` 解耦、溫控節流與 Fail-Safe 失效安全）。
4. **可靠地啟動、監控與回收 Worker**（獨立隔離 `.venv`、標準化契約、7 步驟優雅取消、本機安全 HTTP API 與零依賴 MCP Stdio Server）。

---

## ✨ 核心架構特色

- **🔒 三層 `VRAM-Gate` 資源仲裁**：結合「Registry Lock 原子讀寫租約（TTL / Heartbeat / 防 PID 重用 / Fencing Token）」＋「外部 GPU 即時觀測」＋「不重複扣除之動態入場審查 (`VRAM_admission = VRAM_free,observed - VRAM_safety - VRAM_pending`)」，並支援抽象化 `EvictionProvider` 卸載與事後複驗。
- **🎬 `GPU_ENCODE` (NVENC) 獨立解耦**：自 M3-B 起依硬體 `nvenc_supported` 正式啟用 `GPU_ENCODE` session 仲裁，可與 `GPU_COMPUTE` 任務在單卡上安全並發。
- **🌡️ 四態溫控節流守衛 (`ThermalGuard`)**：以 `NORMAL` / `COOLING` / `CRITICAL` / `SENSOR_DEGRADED` 四態狀態機搭配遲滯時間調節合作式 Worker 節奏。
- **🛡️ 失效安全資源管理 (`Fail-Safe`)**：GPU 探測失敗、VRAM 讀值異常、租約損壞或卸載失敗時，對 GPU 任務採 **Fail-Closed** 拒絕；純 CPU 任務可獨立安全降級。
- **🧩 零重型依賴 Core OS ＋ 隔離 Workers ＋ 零依賴 HTTP/MCP 介面**：核心底座純 Python 3.10+ 標準庫，提供 CLI (`lgpu`)、Python SDK、本機安全 HTTP API (`lgpu serve`) 與 JSON-RPC 2.0 MCP Stdio Server (`lgpu mcp`)。

---

## 🏗️ 系統架構與分期路線

```mermaid
flowchart TD
    Caller["CLI (`lgpu`) / Python SDK / HTTP API (`lgpu serve`) / MCP (`lgpu mcp`)"] --> Core
    subgraph Core["LocalGPU-OS Core (純標準庫輕量資源仲裁底座)"]
        H["HardwareDetector & ThermalGuard"]
        G["3-Layer VRAM-Gate (Lock · External Monitor · Admission · GPU_ENCODE)"]
        R["Worker Runtime (Manifest v1.0 · Lifecycle · 7-Step Cancel)"]
    end
    Core --> W1["M1-D & M2-A: ocr_pdf<br/>(PyMuPDF + RapidOCR + Quality Triage)"]
    Core --> W2["M2-B: text_embedding<br/>(ONNX GPU + BAAI/bge-m3 零 PyTorch)"]
    Core --> W3["M3-A: local_llm<br/>(嚴格回環 Ollama / OpenAI-Compat)"]
    Core --> W4["M3-B: video_nvenc<br/>(FFmpeg NVENC h264/hevc/av1 · GPU_ENCODE)"]
    Core --> W5["M3-C: speech_asr<br/>(FFmpeg 16kHz PCM + faster-whisper)"]
```

- **M0（✅ 已凍結 — `m0-prd-v1.1.2-frozen`）**：規格定案與治理基線（[PRD.md](PRD.md)、[GLOSSARY.md](GLOSSARY.md)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
- **M1-A ~ M1-D（✅ 已完成並實機驗收）**：Hardware Foundation (`lgpu doctor`)、Resource Arbitration (`lgpu status`)、Worker Runtime (`lgpu run` + Python SDK)、分層離線 `ocr_pdf` Worker。
- **M2-A ~ M2-C（✅ 已完成並實機驗收）**：本機 Quality Triage、`text_embedding` Worker (`BAAI/bge-m3` FP16 ONNX)、本機安全 HTTP API (`lgpu serve`)。
- **M3-A ~ M3-C（✅ 已完成並驗收）**：
  - `M3-A`：[workers/local_llm](workers/local_llm/README.md) — 嚴格回環白名單離線 LLM 批次推論 Worker（Ollama / OpenAI-compat）。
  - `M3-B`：[workers/video_nvenc](workers/video_nvenc/README.md) — Core OS `GPU_ENCODE` 啟用 ＋ NVENC 硬體影音轉碼 Worker（RTX 4060 `h264_nvenc` 實機驗收）。
  - `M3-C`：[workers/speech_asr](workers/speech_asr/README.md) — FFmpeg 16kHz PCM + `faster-whisper` 四軌原子輸出離線語音轉錄 Worker。
- **M4-A ~ M4-B（✅ 已完成並驗收）**：
  - `M4-A`：零依賴 JSON-RPC 2.0 MCP Stdio Server（`lgpu mcp`，6 個工具、Stdio 0-Byte 汙染保證、[docs/M4-A_MCP_SERVER_SPEC.md](docs/M4-A_MCP_SERVER_SPEC.md)）。
  - `M4-B`：四語系文件發布（繁中 / English / 简体中文 / 日本語）。
- **M5（✅ 已完成並驗收）**：`pyproject.toml` 正式封裝（`pip install -e .` 提供 `lgpu` 指令）、`lgpu install-worker` 隔離環境一鍵建置、GitHub Actions 雙平台 CI（Ubuntu / Windows × Python 3.10 / 3.12）與 `lgpu serve` 內建本機即時監控面板（`/dashboard`）。

---

## 🚀 快速開始 (Quick Start)

```powershell
# 1. 取得程式碼並以可編輯模式安裝（零外部依賴，直接啟用 lgpu 指令）
git clone https://github.com/etrnya/LocalGPU-OS.git
cd LocalGPU-OS
pip install -e .

# 2. 硬體健檢與即時資源仲裁狀態
lgpu doctor --json
lgpu status --json

# 3. 一鍵建置隔離 Worker 環境（例如 ocr_pdf / text_embedding / local_llm / video_nvenc / speech_asr）
lgpu install-worker local_llm

# 4. 執行隔離離線 Worker
lgpu run video_nvenc `
  --input-manifest .\inputs\videos_manifest.json `
  --allowed-root .\inputs `
  --allow-cpu-fallback `
  --json `
  -- --output-dir .\output\nvenc_01 --codec h264 --preset p4

# 5. 一鍵開啟本機即時監控面板（自動啟動 127.0.0.1:8765、開啟瀏覽器並自動連線）
#    Windows 使用者亦可直接雙擊專案根目錄的「啟動監控面板.bat」
lgpu dashboard

# 6. 或啟動純後端本機安全 HTTP API（僅綁定 127.0.0.1 + Bearer Token）
lgpu serve `
  --port 8765 `
  --allowed-root .\inputs `
  --allowed-workers ocr_pdf,text_embedding,local_llm,video_nvenc,speech_asr

# 7. 啟動零依賴 MCP Stdio Server（供 IDE / AI Agent 掛載）
lgpu mcp `
  --allowed-root .\inputs `
  --allowed-workers ocr_pdf,text_embedding,local_llm,video_nvenc,speech_asr

# 8. 執行全倉測試（M1-A ~ M5，共 93 項）
python -m unittest discover -s tests -v
```

### 🖥️ 本機即時監控面板（Web Dashboard）

- **Windows 一鍵雙擊**：直接執行專案根目錄的 [`啟動監控面板.bat`](啟動監控面板.bat)，即自動啟動 `127.0.0.1:8765` 監控服務並開啟瀏覽器自動連線，關閉終端視窗即停止服務。
- **跨平台命令列**：於任意終端執行 `lgpu dashboard`（或 `lgpu serve --open`）。
- **安全設計**：純離線零外部 CDN、0 處 `innerHTML`、嚴格 CSP (`connect-src 'self'`)；一次性 Bearer Token 透過本機 `#token=` fragment 傳入後立即從網址列清除，僅保留於瀏覽器 `sessionStorage`。

---

## 📄 專案文件

- [產品需求規格書 (PRD.md — v1.1.2 Frozen)](PRD.md) · [專案術語字典 (GLOSSARY.md)](GLOSSARY.md)
- [M1-A 硬體基礎規格](docs/M1-A_DESIGN_AND_TEST_SPEC.md) · [M2-A 品質分診規格](docs/M2-A_QUALITY_TRIAGE_SPEC.md) · [M2-B 向量化規格](docs/M2-B_EMBEDDING_WORKER_SPEC.md) · [M2-C 安全 HTTP API 規格](docs/M2-C_LOCAL_HTTP_API_SPEC.md)
- [M3-A 離線 LLM 規格](docs/M3-A_LOCAL_LLM_WORKER_SPEC.md) · [M3-B NVENC 影音規格](docs/M3-B_VIDEO_NVENC_WORKER_SPEC.md) · [M3-C 離線語音規格](docs/M3-C_SPEECH_ASR_WORKER_SPEC.md) · [M4-A MCP Server 規格](docs/M4-A_MCP_SERVER_SPEC.md)
- [互動式離線使用教學 (docs/USER_GUIDE.html)](docs/USER_GUIDE.html) · [開發與協作指南 (DEVELOPMENT_GUIDE.md)](DEVELOPMENT_GUIDE.md) · [第三方授權清單 (THIRD_PARTY_NOTICES.md)](THIRD_PARTY_NOTICES.md)

---

## ⚖️ 授權協議 (License)

本專案原始碼採用 [Apache License 2.0](LICENSE) 開源授權（第三方套件與模型權重請參閱 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。  
Copyright © 2026 **etrnya**.
