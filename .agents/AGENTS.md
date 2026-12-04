# 🤖 LocalGPU-OS AI Agent 專案專規與防坑指南 (.agents/AGENTS.md)

> **適用範圍**：本文件為 `LocalGPU-OS` 專案層級 AI 開發規範（對應全域 `AGENTS.md` Rule 6）。任何 AI 助理在修改本儲存庫前，**必須先完整閱讀本文件**，並嚴格對齊 [GLOSSARY.md](../GLOSSARY.md) 與 [PRD.md](../PRD.md)（`v1.1.2` Frozen）。

---

## 1. 不可違反的架構鐵律 (Hard Invariants)

1. **Core OS 零重型依賴不變量**：
   - `src/localgpu_os/` **嚴禁**引入 `torch`、`onnxruntime`、`paddle`、`tensorflow`、`pymupdf`、`numpy`、`tokenizers` 或任何重型 AI 套件；核心底座僅使用 Python 3.10+ 標準庫（`psutil` 為唯一可選輔助）。
   - 所有 AI 推論與文件處理依賴必須嚴格隔離於各自的 `workers/<worker_id>/.venv`。
2. **`RUNTIME_OFFLINE` 與雲端權限邊界**：
   - Core OS 與所有官方 Worker 在執行期一律宣告並遵守 `network_policy: "RUNTIME_OFFLINE"`，禁止主動連網、禁止動態下載 HuggingFace/模型權重、禁止發送遙測。
   - 模型下載僅允許於獨立的 `INSTALL_PHASE` 工具腳本（如 `workers/text_embedding/install_model.py`）執行，並強制生成 64 字元 SHA-256 清單（`model_checksums.json`）。
   - `ocr_pdf` 的 `Quality Triage` (`needs_vision_review: true`) 僅為本機風險提示，**嚴禁**將雲端 Vision API 呼叫混入 `ocr_pdf` Worker。
3. **誠實的保證邊界 (Honest Guarantees)**：
   - 不可宣稱 `Admission Grant` 保證絕不 OOM。
   - 不可把 Heartbeat 逾時等同 Worker 已死亡；回收前必須交叉驗證 `pid`、`pid_create_time` 與 OS 程序狀態（無法確認即回傳 `LEASE_RECLAIM_BLOCKED`）。
   - 不可把裝置層級 `VRAM_free,observed` 再重複扣除 `external_vram_mib`（正確公式：`VRAM_admission = max(0, VRAM_free,observed - VRAM_safety - VRAM_pending)`）。
   - 未知或無法取得之硬體欄位一律輸出 `null` / `UNKNOWN`，**嚴禁偽填 `0` 或 `0.0`**。
4. **安全與隱私不變量**：
   - 全倉程式碼（含 `src/` 與 `workers/`）必須維持 **`0 shell=True`**、**`0 eval()`**、**`0 exec()`**（由單元測試 AST 自動掃描把關）。
   - `OllamaEvictionProvider` 等任何本機服務探測必須嚴格限制於 loopback HTTP 白名單（`127.0.0.1` / `localhost` / `[::1]`），杜絕 SSRF。
   - 嚴禁提交 `.venv/`、`workers/*/models/`、`.localgpu_os/` 或任何模型二進位檔至 Git。
   - 授權維持 Apache License 2.0，作者／版權宣告統一使用 **`etrnya`**。

---

## 2. 實戰防坑清單 (Project-Specific Pitfalls)

1. **「要求 CUDA」≠「實際跑在 CUDA」**：
   - `onnxruntime-gpu 1.32.0` 缺少 CUDA 13 / cuDNN 9 DLL 時會靜默退回 `CPUExecutionProvider`。
   - **必做做法**：在建立 `ort.InferenceSession` 前先呼叫 `ort.preload_dlls(cuda=True, cudnn=True)`，並在 Session 建立後實查 `session.get_providers()` 驗證 `"CUDAExecutionProvider"` 真正處於 active 狀態（輸出 `cuda_verified: bool`）。
2. **VRAM 資源申請須以實機淨增峰值定額**：
   - 不可用 `.onnx` 檔案大小估算 VRAM（例如 `RapidOCR` 模型僅 ~16 MB，但 RTX 4060 實測淨增峰值達 `+1,468 MiB` → 定額 `2048 MiB`；`BAAI/bge-m3` FP16 模型 `1,081 MiB`，實測淨增峰值 `+2,159 MiB` → 定額 `3072 MiB`）。
3. **Windows 安全目錄交易替換 (`.staging → .old → commit`)**：
   - Windows 上 `os.replace()` 無法直接覆蓋非空目錄。
   - **標準流程**：寫入 `.staging` 並 `fsync` → 驗證輸出檔案與 SHA-256 → 既有目標目錄 `os.replace` 移至 `.old` → `.staging` `os.replace` 提交為正式目標 → 失敗則自動還原 `.old` 並清除 `.staging` → 成功後才刪除 `.old`。
4. **多 GB 模型檔 SHA-256 必須串流計算**：
   - 驗證 `model.onnx` / `model.onnx_data` 時禁止使用 `path.read_bytes()` 一次讀入 RAM，必須以 chunk（如 1 MiB）串流更新 `hashlib.sha256()`。
5. **Windows `huggingface-hub` `hf_xet` 下載卡死避坑**：
   - 在 `INSTALL_PHASE` 模型下載腳本中，必須於 `import huggingface_hub` 前設定 `os.environ.setdefault("HF_HUB_DISABLE_XET", "1")` 與 `HF_HUB_DISABLE_SYMLINKS_WARNING=1`，強制走標準 HTTPS 串流下載。
6. **CLI `argparse` 透傳參數切分**：
   - `lgpu run` 傳遞 Worker 專屬參數時，必須在 `parse_args()` 前以 `"--"` 顯式切分，不可在位置參數後直接依賴 `nargs=argparse.REMAINDER` 導致 `--json` / `--workers-dir` 被吞吃。
7. **跨程序檔案鎖與多執行緒測試**：
   - Windows `msvcrt.locking` 鎖檔須保持常駐不刪除並確保至少 1 Byte 內容；修改 `VramGate` / `FileLeaseStore` 後務必跑通 `test_m1b_resource_arbitration.py` 的真實跨程序互斥測試。

---

## 3. 修改後的必跑靜態斷言與回歸門禁

任何程式碼修改完成後，必須在專案根目錄執行全倉測試並確認 **Exit Code 0**：

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
```

- 當前基線（`m5-packaging-ci-dashboard-v1.0.0`）：**93 / 93 PASS**（涵蓋 M1-A ~ M1-D、M2-A/B/C、M3-A/B/C、M4-A MCP Server、M5 開源封裝／CI／本機即時監控面板，以及免 `PYTHONPATH` 之 RTX 4060 實機 CUDA / NVENC 驗證）。
- 嚴禁為求測試通過而停用、跳過或弱化既有的 Fail-Closed / AST 資安 / 回滾斷言。
