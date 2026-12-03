# 🧠 `text_embedding` — LocalGPU-OS Offline Text Embedding Worker (M2-B)

> **核心定位**：基於純 `onnxruntime-gpu` + Rust `tokenizers` + `numpy` 的輕量離線文字向量化 Worker（**零 PyTorch 依賴**），預設支援 **`BAAI/bge-m3`**（1024 維、中英多語、MIT 授權），並輸出與 `ZeroRAG` 原生相容的 little-endian `Float32` 二進位向量（`embeddings.bin`）。

---

## 1. 隔離環境安裝 (`INSTALL_PHASE`)

```powershell
# 1. 建立獨立 Python 3.12 隔離虛擬環境（與 Core OS 零重型依賴解耦）
python -m venv workers/text_embedding/.venv

# 2. 安裝 ONNX Runtime GPU + CUDA 13 / cuDNN 9 + tokenizers
workers/text_embedding/.venv/Scripts/python.exe -m pip install -r workers/text_embedding/requirements.txt

# 3. 下載離線 BAAI/bge-m3 ONNX 模型並生成 SHA-256 完整性清單
workers/text_embedding/.venv/Scripts/python.exe workers/text_embedding/install_model.py --profile bge-m3-fp16
```

> 💡 **網路政策**：`install_model.py` 僅於 `INSTALL_PHASE` 使用；正式執行時 Worker 嚴格遵守 `RUNTIME_OFFLINE`，載入前強制驗證 `model_checksums.json` 中所有模型與斷詞器檔案之 SHA-256。

---

## 2. 透過 Core OS 執行 (`RUNTIME_OFFLINE`)

```powershell
$env:PYTHONPATH="src"
python -m localgpu_os.presentation.cli run text_embedding `
  --input-manifest .\inputs\manifest.json `
  --allowed-root .\inputs `
  --allow-cpu-fallback `
  --json `
  -- --output-dir .\output --job-id embed_001 --batch-size 16 --max-length 512
```

### 支援的輸入格式
- **`.jsonl`**：每行 `{"id": "...", "text": "...", "metadata": {...}}`
- **`.json`**：陣列 `[{"id", "text"}, ...]`、`ZeroRAG` `{"chunks": [...]}` 或單筆物件 `{"id", "text"}`
- **`.txt` / `.md`**：整檔單筆，或加 `--split-paragraphs` 依空行分段

### 輸出檔案契約 (`<output_dir>/<job_id>/`)
- **`embeddings.bin`**：little-endian `float32` L2-normalized 向量矩陣（`valid_vector_count * dimensions * 4` bytes），可直接由 `ZeroRAG` 的 `new Float32Array(buffer)` 或 `np.fromfile(..., dtype='<f4').reshape(-1, 1024)` 讀取。
- **`records.json`**：每筆輸入之 `record_id`、`vector_index`（空白文字標記 `SKIPPED_EMPTY` / `null`）、`token_count`、`text_sha256` 與 `metadata`。
- **`metadata.json`**：模型指紋、維度、`embeddings_bin_sha256`、`records_json_sha256`、`cuda_verified` 與實測吞吐量。
