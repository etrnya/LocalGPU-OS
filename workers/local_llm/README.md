# 🤖 `local_llm` Worker (M3-A — Offline Local LLM)

隔離式離線本地 LLM 批次推論 Worker，透過嚴格回環 HTTP 白名單（僅允許 `127.0.0.1` / `localhost` / `[::1]`）對接本機 **Ollama**（`/api/generate`）或 **OpenAI-compatible** 離線推論服務（如 `llama-server`），受 `LocalGPU-OS` 三層 `VRAM-Gate` 與 `ThermalGuard` 保護。

## 安裝隔離虛擬環境（零外部依賴）

```powershell
python -m venv workers/local_llm/.venv
```

## 使用範例

```powershell
$env:PYTHONPATH="src"
python -m localgpu_os.presentation.cli run local_llm `
  --input-manifest .\inputs\prompts_manifest.json `
  --allowed-root .\inputs `
  --allow-cpu-fallback `
  --json `
  -- --output-dir .\output\llm_job_001 --job-id llm_001 --model qwen2.5:7b-instruct --keep-alive 0
```

詳細規格見 [docs/M3-A_LOCAL_LLM_WORKER_SPEC.md](../../docs/M3-A_LOCAL_LLM_WORKER_SPEC.md)。
