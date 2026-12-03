# 🛠️ M2-B Engineering Design & Test Specification: Offline Text Embedding Worker (`text_embedding`)

> **階段編號**：`M2-B`（獨立開發分支 `feat/m2b-embedding-worker`，保留已封存之 M1 與 M2-A 基線 `m2-a-quality-triage-v1.0.0` 不動）  
> **目標模組**：`workers/text_embedding`（純 ONNX Runtime GPU 離線向量化 Worker，預設模型 `BAAI/bge-m3`）  
> **核心定位**：提供與 `ZeroRAG`、第二大腦（`notion-dkms`）及本機知識庫原生相容的高效能離線文字向量化能力，**免安裝 PyTorch、零雲端 API 費用、嚴守 `RUNTIME_OFFLINE` 與 `VRAM-Gate` 仲裁契約**。

---

## 1. 權限邊界與核心不變量 (Boundary & Invariants)

1. **零重型核心依賴**：Core OS (`src/localgpu_os`) 維持零重型 AI 套件依賴；`text_embedding` Worker 嚴格隔離於 `workers/text_embedding/.venv`（複用 `ocr_pdf` 已實機驗證的 `onnxruntime-gpu` + CUDA 13 / cuDNN 9 + `tokenizers` + `numpy` 輕量堆疊，**不安裝 PyTorch**）。
2. **`RUNTIME_OFFLINE` 網路政策**：
   - `INSTALL_PHASE`：僅允許由獨立安裝腳本（`workers/text_embedding/install_model.py`）下載 `BAAI/bge-m3` ONNX 權重與 `tokenizer.json` 至本機 `workers/text_embedding/models/` 並生成 `model_checksums.json`（64 字元 SHA-256）。
   - `RUNTIME_OFFLINE`：Worker 執行期嚴禁連網、嚴禁動態下載 HuggingFace 模型或發送任何遙測。
3. **載入前完整性驗證 (Fail-Closed)**：初始化 `onnxruntime.InferenceSession` 前，必須先比對 `model_checksums.json` 驗證模型檔（含 external data 如 `model.onnx_data`）與 `tokenizer.json` 的 SHA-256；任一檔案缺失或雜湊不符立即拒絕執行。
4. **實證 CUDA 驗證**：呼叫 `onnxruntime.preload_dlls()` 後建立 Session，並實查 `session.get_providers()` 確認 `"CUDAExecutionProvider"` 真正啟用（`cuda_verified: true`）；若未啟用且指定 `--strict-backend` 則立即失敗，否則記錄 `fallback_reason` 並安全降級至 `CPUExecutionProvider`。
5. **數值與輸出完整性**：所有有效輸出向量必須為 little-endian `float32`、有限實數（零 `NaN` / `±Inf`）、經 L2 Normalization（$\|v\|_2 \in [0.999, 1.001]$），且採 Windows 安全目錄交易替換（`.staging → .old → commit`）保證失敗絕不破壞既有有效輸出。

---

## 2. Worker Manifest 契約 (`workers/text_embedding/worker.json`)

- `schema_version`: `"1.0"`
- `worker_id`: `"text_embedding"`
- `entrypoint`: `{"module": "text_embedding_worker", "args": []}`
- `resources`:
  - `GPU_COMPUTE`: `1 slot` (`exclusive: true`)
  - `GPU_MEMORY`: **`3072 MiB`**（RTX 4060 Laptop 實測 `BAAI/bge-m3` FP16 ONNX 載入＋16 筆批次推論淨增峰值 VRAM 為 `+2,159 MiB`，預留 `~913 MiB` 安全餘裕供長序列 activation arena 使用）
- `fallback_policy`: `cpu_supported: true`, `cpu_backend: "cpu_int8"`, `max_cpu_threads: 4`, `max_system_memory_mib: 4096`
- `network_policy`: `"RUNTIME_OFFLINE"`
- `file_limits`: `max_file_size_bytes: 104857600` (100 MiB), `min_free_disk_mib: 512`, `allow_base64_payload: false`

---

## 3. 輸入與雙軌輸出契約 (Input & ZeroRAG-Compatible Output)

### 3.1 支援的輸入檔案格式（經 `LOCALGPU_INPUT_MANIFEST` 傳入）
| 副檔名 | 支援結構 | `record_id` 規則 |
| :--- | :--- | :--- |
| `.jsonl` | 每行一筆 JSON：`{"id": "...", "text": "...", "metadata": {...}}` | 優先取 `id`，缺漏時自動生成 `<stem>_<line:05d>` |
| `.json` | ① JSON 陣列 `[{"id", "text"}, ...]` ② `{"chunks": [{"id", "text"}, ...]}`（ZeroRAG `chunks.json` 原生格式） ③ 單一物件 `{"id", "text"}` | 優先取 `id` / `chunk_id`，缺漏時自動生成 `<stem>_<idx:05d>` |
| `.txt` / `.md` | 預設整檔單筆；若指定 `--split-paragraphs` 則依空行切分段落 | `<stem>` 或 `<stem>_p<idx:04d>` |

- **空白文字處理契約**：`text.strip() == ""` 之筆數不送入模型推論，於 `records.json` 標記 `status: "SKIPPED_EMPTY"`、`vector_index: null`，並累計於 `metadata.json` 的 `skipped_empty_count`。確保 `embeddings.bin` 僅收錄有效向量，無零向量污染。

### 3.2 雙軌原子輸出目錄結構 (`<output_dir>/<job_id>/`)
1. **`embeddings.bin`**：
   - 純二進位 **little-endian `float32`** 矩陣（`<f4`），大小嚴格等於 `valid_vector_count * dimensions * 4` bytes。
   - 原生相容 `ZeroRAG` 的 `new Float32Array(arrayBuffer)` 與 Python `np.fromfile(..., dtype='<f4').reshape(-1, dimensions)`。
   - 若該檔全部皆為空白文字（`valid_vector_count == 0`），寫入 0-byte `embeddings.bin` 並於 `metadata.json` 明確記錄。
2. **`records.json`**：
   - 每筆輸入對應的結構化索引：
     ```json
     {
       "schema_version": "1.0",
       "source_file": "chunks.json",
       "dimensions": 1024,
       "records": [
         {
           "record_id": "chunk_001",
           "vector_index": 0,
           "status": "EMBEDDED",
           "char_count": 128,
           "token_count": 46,
           "text_sha256": "<64-hex>",
           "metadata": {}
         }
       ]
     }
     ```
3. **`metadata.json`**：
   - 完整審計與資源指標：包含 `model_id` (`BAAI/bge-m3`)、`dimensions` (`1024`)、`dtype` (`"float32"`)、`endianness` (`"little"`)、`normalized` (`true`)、`pooling` (`"cls"`)、`max_length`、`batch_size`、`total_records`、`valid_vector_count`、`skipped_empty_count`、`embeddings_bin_sha256`、`records_json_sha256`、`backend_audit`（含 `requested_backend`, `actual_backend`, `cuda_verified`, `active_providers`, `checksums_verified`, `model_manifest`, `fallback_reason`）、`processing_time_ms`、`throughput_texts_per_sec`。

---

## 4. 推論管線與 7 步驟取消協議

1. **分批推論 (Batching)**：將有效文字依 `--batch-size`（預設 `16`）切批，透過 HuggingFace `tokenizers`（Rust 原生高速斷詞，無 PyTorch 依賴）以 `--max-length`（預設 `512`，上限 `8192`）截斷與補齊，送入 ONNX Session。
2. **Pooling 與 L2 Normalization**：
   - `cls`（`bge-m3` 預設）：取 `last_hidden_state[:, 0, :]`。
   - `mean`（選配，供其他 ONNX 模型使用）：依 `attention_mask` 計算加權平均。
   - L2 Normalization：`vec / max(||vec||_2, 1e-12)`，轉型 `<f4` 並驗證 `np.isfinite(vec).all()`。
3. **批次間取消檢查**：每個 Batch 執行前檢查 `ctx.check_cancelled()`；若收到取消訊號，立即停止推論、不提交半成品、清理暫存、釋放 Lease 並寫入 `WORKER_CANCELLED`。

---

## 5. 測試與驗收矩陣 (`tests/test_m2b_embedding_worker.py`)

| 測試編號 | 測試情境 | 驗證重點 |
| :---: | :--- | :--- |
| **`E1`** | 輸入解析契約（`.jsonl`, `.json` array, ZeroRAG `chunks.json`, `.md`, 空白文字與損壞 JSON） | 正確解析各格式、保留 `metadata`、空白筆標記 `SKIPPED_EMPTY` 且 `vector_index=null`、損壞 JSON 明確報錯。 |
| **`E2`** | 模型 SHA-256 完整性防竄改 | 正常校驗通過；任意 1-bit 竄改、缺檔或 `model_checksums.json` 格式錯誤立即 Fail-Closed 拒絕載入。 |
| **`E3`** | 合成 ONNX 真實推論與輸出契約 | 使用離線動態建構之合法 ONNX 圖執行真實 `onnxruntime.InferenceSession`，驗證 CLS/Mean Pooling、L2 Norm $\approx 1.0$、零 NaN/Inf、`embeddings.bin` 位元組大小與 `Float32` 解讀精確無誤、SHA-256 吻合。 |
| **`E4`** | Windows 安全目錄交易替換與回復 | 既有有效輸出存在時，若新工作寫入／驗證失敗，自動回滾保留舊輸出完好無損，不留 `.staging` / `.old` 殘留。 |
| **`E5`** | 多批次優雅取消協議 | 模擬批次中途寫入取消控制檔，確認 Worker 立即中止剩餘批次、釋放 Lease、寫入 `WORKER_CANCELLED` 且不產出半成品。 |
| **`E6`** | Core OS `WorkerRuntime` 整合與靜態安全稽核 | `workers/text_embedding/worker.json` 通過 `WorkerRegistry` 驗證；全倉 AST 掃描確認 `0 shell=True` 與 `0 eval/exec`。 |
| **`E7`** | RTX 4060 Laptop 實機 `BAAI/bge-m3` ONNX CUDA 驗收 | 驗證 `cuda_verified == True`、實測淨增峰值 VRAM 與吞吐量、驗證繁中/英文語意相似句 Cosine Similarity 顯著高於無關句。 |
