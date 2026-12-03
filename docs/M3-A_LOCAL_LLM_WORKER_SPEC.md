# M3-A Engineering Specification: Offline Local LLM Worker (`local_llm`)

- **Milestone**: `M3-A`
- **Status**: Implemented
- **Owner**: `etrnya`
- **Network Policy**: `RUNTIME_OFFLINE` (strict loopback IPC only: `127.0.0.1` / `localhost` / `[::1]`)
- **Core OS Invariant**: Zero heavy dependencies added to `src/localgpu_os/`; worker executes in isolated `workers/local_llm/.venv` using Python 3.10+ standard library only.

---

## 1. Purpose & Boundary

`local_llm` is a cooperative, isolated LocalGPU-OS worker that dispatches batch text-generation prompts to a **local loopback LLM runtime** (Ollama `/api/generate` by default, or OpenAI-compatible loopback `/v1/chat/completions` such as `llama-server`) under `VramGate` arbitration.

### Hard Security & Guarantee Boundaries
1. **Strict Loopback Allowlist (SSRF Prevention)**:
   - Only `http://127.0.0.1:<port>`, `http://localhost:<port>`, and `http://[::1]:<port>` are permitted.
   - Any non-HTTP scheme (`file://`, `https://`, `ftp://`) or non-loopback hostname/IP is rejected immediately before opening any socket.
2. **No Cloud Fallback**:
   - Strictly `RUNTIME_OFFLINE`. Never routes prompts to external cloud APIs.
3. **VRAM Release Cooperation**:
   - Supports `--keep-alive` (default `"0"` for Ollama) so Ollama releases model VRAM immediately after the batch completes when desired.
4. **Honest Guarantees**:
   - `GPU_MEMORY` manifest reservation (`4096 MiB` default for 7B/8B Q4 models) is an admission estimate; callers running larger quantized models should verify host VRAM via `lgpu doctor`.

---

## 2. Input Contract (`LOCALGPU_INPUT_MANIFEST`)

Input files referenced in `LOCALGPU_INPUT_MANIFEST` may be:
- `.jsonl`: One JSON object per line.
- `.json`: Either a JSON array of prompt objects or `{"items": [...]}`.

Each prompt item supports:
```json
{
  "id": "item_001",
  "prompt": "Summarize the key points in Traditional Chinese.",
  "system": "You are a concise technical assistant.",
  "format": "json"
}
```
- Empty or whitespace-only `prompt` items are recorded with `status: "SKIPPED_EMPTY"` without invoking the LLM endpoint.

---

## 3. CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--output-dir` | *(required)* | Target directory for atomic `.staging -> .old -> commit` output |
| `--job-id` | `local_llm_job` | Job identifier recorded in metadata |
| `--backend` | `ollama` | `ollama` (`/api/generate`) or `openai_compat` (`/v1/chat/completions`) |
| `--endpoint` | `http://127.0.0.1:11434` | Loopback-only HTTP base URL |
| `--model` | `qwen2.5:7b-instruct` | Local model tag |
| `--temperature` | `0.2` | Sampling temperature (`0.0` ~ `2.0`) |
| `--max-tokens` | `1024` | Max generated tokens (`1` ~ `32768`) |
| `--keep-alive` | `0` | Ollama `keep_alive` value (e.g. `0`, `5m`) |
| `--request-timeout` | `120.0` | Per-item HTTP read timeout in seconds |
| `--format-json` | `false` | Request structured JSON output from the local model |

---

## 4. Output Contract (Atomic Directory Replacement)

Written via Windows-safe `.staging -> .old -> commit` directory swap:
- `results.jsonl`: One JSON record per input item (`id`, `source_file`, `status`, `response_text`, `parsed_json`, `prompt_tokens`, `completion_tokens`, `elapsed_ms`, `error`).
- `summary.json`: Batch counts (`total_items`, `succeeded`, `skipped_empty`, `failed`, `cancelled`, `total_prompt_tokens`, `total_completion_tokens`, `elapsed_ms`).
- `metadata.json`: Worker version, `job_id`, `backend`, `endpoint`, `model`, `compute_backend`, `sha256` checksums of `results.jsonl` and `summary.json`.

---

## 5. Cooperative 7-Step Cancellation

Between every prompt item, the worker polls `ctx.check_cancelled()`. When cancelled:
- Stops submitting further prompts immediately.
- Does not overwrite any previously committed valid output directory.
- Exits with code `130` so Core OS records `CANCELLED` cleanly.
