# 🧑‍💻 LocalGPU-OS 開發與協作指南 (DEVELOPMENT_GUIDE.md)

> **專案定位**：與 AI 模型及應用程式無關的本機運算資源仲裁層  
> **授權協議**：Apache License 2.0（Copyright © 2026 `etrnya`；第三方依賴見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）  
> **已驗證主平台**：Windows 11 + NVIDIA CUDA（實機於 RTX 4060 Laptop 8GB 驗證）；次驗證平台：Linux + NVIDIA CUDA；無 GPU 時支援 `CPU_INT8` 安全降級。

---

## 1. 專案目錄與 DDD 分層架構

`LocalGPU-OS` 嚴格遵守「**輕量零重型依賴 Core OS** ＋ **隔離 `.venv` Workers**」雙層解耦設計：

```text
LocalGPU-OS/
├── PRD.md                            # 產品需求規格書 (v1.1.2 M0 Frozen)
├── GLOSSARY.md                       # 專案術語字典 (所有命名與列舉唯一真值源)
├── THIRD_PARTY_NOTICES.md            # 第三方套件與模型權重授權聲明
├── .agents/AGENTS.md                 # AI 助理專用專案規則與防坑指南
├── docs/                             # 各里程碑工程設計規格與離線教學
│   ├── M1-A_DESIGN_AND_TEST_SPEC.md
│   ├── M2-A_QUALITY_TRIAGE_SPEC.md
│   ├── M2-B_EMBEDDING_WORKER_SPEC.md
│   └── USER_GUIDE.html
├── src/localgpu_os/                  # Core OS (純 Python 3.10+ 標準庫)
│   ├── domain/                       # 領域層：Enums, Hardware, Lease, Policy, Worker Manifest
│   ├── application/                  # 應用層：DoctorService, VramGate, ThermalGuard, WorkerRuntime
│   ├── infrastructure/               # 基礎設施層：NvidiaDetector, RegistryLock, FileLeaseStore, WorkerRegistry, OllamaEvictionProvider
│   ├── presentation/                 # 表現層：CLI (`lgpu doctor | status | run`)
│   └── sdk.py                        # Python SDK (`LocalGpuClient`, `WorkerContext`)
├── workers/                          # 隔離 Worker（各自獨立 .venv 與 worker.json）
│   ├── ocr_pdf/                      # M1-D + M2-A：PyMuPDF + RapidOCR + Local Quality Triage
│   └── text_embedding/               # M2-B：ONNX Runtime GPU + BAAI/bge-m3 (零 PyTorch)
└── tests/                            # 全倉標準庫 unittest 測試套件 (M1-A ~ M2-B)
```

---

## 2. 本機開發環境建置

### 2.1 Core OS（免安裝第三方套件）
- 需要 **Python 3.10+**（系統預設 Python 即可，無須安裝任何重型依賴）。
- 驗證硬體探測與即時資源狀態：
  ```powershell
  $env:PYTHONPATH="src"
  python -m localgpu_os.presentation.cli doctor --json
  python -m localgpu_os.presentation.cli status --json
  ```

### 2.2 安裝隔離 Worker 虛擬環境（建議 Python 3.12）
每個 Worker 各自擁有獨立的 `.venv`，互不干擾套件版本：

- **`ocr_pdf` Worker（M1-D + M2-A）**：
  ```powershell
  python -m venv workers/ocr_pdf/.venv
  workers/ocr_pdf/.venv/Scripts/python.exe -m pip install -r workers/ocr_pdf/requirements.txt
  ```
- **`text_embedding` Worker（M2-B，`BAAI/bge-m3` FP16 ONNX）**：
  ```powershell
  python -m venv workers/text_embedding/.venv
  workers/text_embedding/.venv/Scripts/python.exe -m pip install -r workers/text_embedding/requirements.txt
  workers/text_embedding/.venv/Scripts/python.exe workers/text_embedding/install_model.py --profile bge-m3-fp16
  ```

---

## 3. 新增一個隔離 Worker 的標準流程

若要孵化新 Worker（例如 M2-C 離線 LLM、M3 NVENC 影音或語音 Worker），請依循以下 SOP：

1. **先寫規格書**：於 `docs/` 建立 `<MILESTONE>_<NAME>_SPEC.md`，明確定義輸入輸出契約、權限邊界、錯誤處理與測試矩陣。
2. **建立目錄與 Manifest**：建立 `workers/<worker_id>/worker.json`，嚴格遵守 `Worker Manifest Contract v1.0`（宣告 `entrypoint.module`、`resources`、`fallback_policy`、`network_policy: "RUNTIME_OFFLINE"`、`file_limits`）。
3. **接入 Core OS SDK**：Worker 入口 `__main__.py` 透過 `WorkerContext.from_env()` 讀取 `LOCALGPU_INPUT_MANIFEST`、依 `ctx.compute_backend` 決定 CUDA/CPU 後端，並於迴圈／批次間定期輪詢 `ctx.check_cancelled()` 執行 7 步驟優雅取消協議。
4. **實機量測 VRAM 並定額**：於目標 GPU 實機量測載入＋推論的淨增峰值 VRAM，加上安全餘裕後回填 `worker.json` 的 `GPU_MEMORY`。
5. **原子輸出與完整性驗證**：模型權重載入前必驗 SHA-256；正式輸出採 `.staging → .old → commit` Windows 安全目錄交易替換。
6. **補齊測試與授權聲明**：新增 `tests/test_<milestone>_<name>.py`，並於 `THIRD_PARTY_NOTICES.md` 登記新增之第三方套件與模型授權。

---

## 4. 測試與品質驗證 SOP

執行全倉測試（無須安裝 `pytest`，使用標準庫 `unittest`）：

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
```

僅執行特定里程碑測試：

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests -p "test_m2b_embedding_worker.py" -v
```

**合併至 `main` 前的必要檢查**：
- 全倉測試 100% PASS（0 Failed, 0 Errors）。
- AST 靜態掃描確認 `0 shell=True`、`0 eval()`、`0 exec()`。
- `git status` 確認 `.venv/`、`workers/*/models/`、`.localgpu_os/` 與暫存檔均未被追蹤。

---

## 5. Git 分支與版本封存規範

- **分支策略**：每個子里程碑於獨立功能分支開發（如 `feat/m2b-embedding-worker`），驗收通過後以 `--ff-only` 合併至 `main`。
- **提交訊息**：採用 Conventional Commits（`feat(m2b): ...`、`fix(security): ...`、`docs(guide): ...`）。
- **里程碑 Tag**：每個完成並實機驗收的子里程碑均建立 Annotated Tag（例如 `m1-d-ocr-pdf-v1.0.0`、`m2-a-quality-triage-v1.0.0`、`m2-b-embedding-worker-v1.0.0`），保留清晰可回溯的穩定基線。
