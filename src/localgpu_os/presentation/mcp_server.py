"""Zero-dependency MCP (Model Context Protocol) Stdio Server for LocalGPU-OS (M4-A).

Strict invariants:
- Pure Python 3.10+ standard library (Core OS zero-dependency invariant).
- Presentation-only adapter delegating all business & security logic to LocalApiService.
- Stdio 0-Byte pollution guarantee: stdout emits ONLY JSON-RPC 2.0 responses;
  diagnostics go strictly to stderr.
- Supports both newline-delimited JSON-RPC (MCP 2024-11-05 / 2025-03-26 stdio)
  and Content-Length LSP-style framing.
"""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from localgpu_os.application.api_service import ApiServiceError, LocalApiService

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "localgpu-os"
SERVER_VERSION = "1.0.0"

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "localgpu_doctor",
        "description": "Probe local GPU hardware profile, live VRAM snapshot, thermal state, and dynamic policy tier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device_index": {"type": "integer", "minimum": 0, "default": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "localgpu_status",
        "description": "Inspect live VRAM-Gate arbitration state, VRAM_pending, VRAM_admission, and active leases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device_index": {"type": "integer", "minimum": 0, "default": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "localgpu_list_workers",
        "description": "List registered and allowed isolated LocalGPU-OS workers and their .venv availability.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "localgpu_run_worker",
        "description": "Submit an asynchronous isolated worker run under VRAM-Gate arbitration.",
        "inputSchema": {
            "type": "object",
            "required": ["worker_id", "input_files"],
            "properties": {
                "worker_id": {"type": "string", "minLength": 1},
                "input_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "device_index": {"type": "integer", "minimum": 0},
                "allow_eviction": {"type": "boolean", "default": False},
                "allow_cpu_fallback": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "localgpu_get_run",
        "description": "Get current status, output directory, and structured result for a submitted worker run.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {
                "run_id": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "localgpu_cancel_run",
        "description": "Trigger the 7-step cooperative cancellation protocol for an active worker run.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {
                "run_id": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
    },
)


class LocalMcpServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server delegating to LocalApiService."""

    def __init__(self, api_service: LocalApiService) -> None:
        self._api = api_service

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request/notification dict."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications carry no id and expect no response
        if msg_id is None:
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto or MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": list(MCP_TOOLS)},
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": "tools/call params must be an object."},
                }
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": "Invalid tool name or arguments."},
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": self._dispatch_tool(tool_name, arguments),
            }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def _dispatch_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if tool_name == "localgpu_doctor":
                data = self._api.doctor(device_index=arguments.get("device_index"))
            elif tool_name == "localgpu_status":
                data = self._api.status(device_index=arguments.get("device_index"))
            elif tool_name == "localgpu_list_workers":
                data = self._api.list_workers()
            elif tool_name == "localgpu_run_worker":
                data = self._api.submit_run(arguments)
            elif tool_name == "localgpu_get_run":
                run_id = str(arguments.get("run_id") or "")
                data = self._api.get_run(run_id)
            elif tool_name == "localgpu_cancel_run":
                run_id = str(arguments.get("run_id") or "")
                data = self._api.cancel_run(run_id)
            else:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {tool_name}"})}],
                }
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
            }
        except ApiServiceError as exc:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"code": exc.code, "status_code": exc.status_code, "message": exc.message},
                            ensure_ascii=False,
                        ),
                    }
                ],
            }
        except Exception as exc:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        ),
                    }
                ],
            }

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> None:
        """Run blocking JSON-RPC 2.0 Stdio loop supporting NDJSON and Content-Length framing."""
        reader = in_stream if in_stream is not None else sys.stdin.buffer
        writer = out_stream if out_stream is not None else sys.stdout.buffer

        while True:
            raw_line = reader.readline()
            if not raw_line:
                break
            stripped = raw_line.strip()
            if not stripped:
                continue

            use_content_length = False
            if stripped.lower().startswith(b"content-length:"):
                use_content_length = True
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                except ValueError:
                    continue
                # Consume remaining headers until blank line
                while True:
                    hdr = reader.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                payload_bytes = reader.read(length)
            else:
                payload_bytes = stripped

            try:
                msg = json.loads(payload_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                resp: dict[str, Any] | None = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                resp = self.handle_message(msg)

            if resp is not None:
                encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                if use_content_length:
                    writer.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii"))
                    writer.write(encoded)
                else:
                    writer.write(encoded + b"\n")
                writer.flush()
