# M4-A Engineering Specification: Zero-Dependency MCP Stdio Server (`lgpu mcp`)

- **Milestone**: `M4-A`
- **Status**: Implemented
- **Owner**: `etrnya`
- **Core OS Invariant**: Pure Python 3.10+ standard library (zero external MCP SDK required in Core OS).
- **Transport**: JSON-RPC 2.0 over Stdio (supports both newline-delimited JSON and `Content-Length` framing; zero non-protocol output on `stdout`).

---

## 1. Exposed MCP Tools

All tools delegate directly to Application-layer `LocalApiService`, inheriting `allowed_root` containment, `allowed_workers` allowlist, safe `extra_args` flag allowlist, server-controlled `output_root`, and 7-step cooperative cancellation:

| Tool Name | Description |
| :--- | :--- |
| `localgpu_doctor` | Probe local GPU hardware profile, live snapshot, admission VRAM, thermal state, and policy tier. |
| `localgpu_status` | Inspect active `VramGate` leases, `VRAM_pending`, `VRAM_admission`, and registry generation. |
| `localgpu_list_workers` | List allowed isolated workers with manifest resources and `.venv` installation status. |
| `localgpu_run_worker` | Submit an asynchronous isolated worker run (`ocr_pdf`, `text_embedding`, `local_llm`, `video_nvenc`, `speech_asr`). |
| `localgpu_get_run` | Query current status and structured result of a submitted `run_id`. |
| `localgpu_cancel_run` | Trigger the 7-step cooperative cancellation protocol for a running `run_id`. |

---

## 2. Client Integration (`mcp_config.json`)

```json
{
  "mcpServers": {
    "localgpu-os": {
      "command": "python",
      "args": [
        "-m", "localgpu_os.presentation.cli", "mcp",
        "--allowed-root", "C:/path/to/workspace/inputs",
        "--allowed-workers", "ocr_pdf,text_embedding,local_llm,video_nvenc,speech_asr"
      ],
      "env": {
        "PYTHONPATH": "C:/path/to/LocalGPU-OS/src"
      }
    }
  }
}
```
