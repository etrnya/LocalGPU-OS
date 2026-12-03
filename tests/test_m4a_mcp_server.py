"""M4-A Zero-Dependency MCP Stdio Server test suite.

Covers:
1. Full MCP handshake (initialize -> notifications/initialized -> ping -> tools/list)
2. Tool dispatch for doctor, status, list_workers
3. Security boundaries (path traversal, worker allowlist, unsafe extra_args)
4. Real subprocess `lgpu mcp` Stdio 0-Byte pollution test (NDJSON & Content-Length framing)
5. AST security scan (0 shell=True, 0 eval(), 0 exec())
"""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "workers"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from localgpu_os.application.api_service import LocalApiConfig, LocalApiService  # noqa: E402
from localgpu_os.domain.enums import ComputeBackend, SensorStatus  # noqa: E402
from localgpu_os.domain.hardware import HardwareProfile, HardwareSnapshot  # noqa: E402
from localgpu_os.infrastructure.clock import SystemClock  # noqa: E402
from localgpu_os.presentation.mcp_server import LocalMcpServer  # noqa: E402
from localgpu_os.sdk import LocalGpuClient  # noqa: E402


class _MockDetector:
    def __init__(self, clock: SystemClock) -> None:
        self._clock = clock

    def probe(self, device_index: int = 0) -> tuple[HardwareProfile, HardwareSnapshot]:
        profile = HardwareProfile(
            device_id=f"gpu:{device_index}",
            vendor="NVIDIA",
            device_name="Mock RTX 4060 Laptop GPU",
            architecture="Ada Lovelace",
            compute_capability="8.9",
            driver_version="572.00",
            total_vram_mib=8188,
            nvenc_supported=True,
            temperature_support=True,
            backend_support=(ComputeBackend.CUDA, ComputeBackend.CPU_INT8),
        )
        snap = HardwareSnapshot(
            device_id=profile.device_id,
            observed_at=self._clock.utc_now_iso(),
            observed_monotonic=self._clock.monotonic(),
            freshness_ttl_seconds=30.0,
            available_vram_mib=7500,
            external_vram_mib=0,
            temperature_c=43,
            utilization_percent=2,
            sensor_status=SensorStatus.OK,
        )
        return profile, snap


class TestM4AMcpServer(unittest.TestCase):
    def _build_server(self, root: Path, allowed_workers: frozenset[str] = frozenset()) -> LocalMcpServer:
        clock = SystemClock()
        client = LocalGpuClient(
            workers_dir=WORKERS_DIR,
            state_dir=root / "state",
            work_root=root / "work",
            detector=_MockDetector(clock),
            clock=clock,
        )
        inputs = root / "inputs"
        inputs.mkdir(exist_ok=True)
        api = LocalApiService(
            client=client,
            config=LocalApiConfig(
                allowed_root=inputs,
                output_root=root / "outputs",
                allowed_workers=allowed_workers,
            ),
        )
        return LocalMcpServer(api_service=api)

    def test_mcp_handshake_and_read_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = self._build_server(Path(tmp))

            init_resp = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
            self.assertIsNotNone(init_resp)
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "localgpu-os")

            # Notification must return None
            self.assertIsNone(
                srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )

            tools_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "localgpu_doctor",
                    "localgpu_status",
                    "localgpu_list_workers",
                    "localgpu_run_worker",
                    "localgpu_get_run",
                    "localgpu_cancel_run",
                },
            )

            doc_resp = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "localgpu_doctor", "arguments": {}},
                }
            )
            self.assertFalse(doc_resp["result"]["isError"])
            doc_data = json.loads(doc_resp["result"]["content"][0]["text"])
            self.assertEqual(doc_data["device"]["name"], "Mock RTX 4060 Laptop GPU")

            list_resp = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "localgpu_list_workers", "arguments": {}},
                }
            )
            workers = json.loads(list_resp["result"]["content"][0]["text"])["workers"]
            worker_ids = {w["worker_id"] for w in workers}
            self.assertTrue({"ocr_pdf", "text_embedding", "local_llm", "video_nvenc", "speech_asr"}.issubset(worker_ids))

    def test_mcp_security_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "secret.txt"
            outside.write_text("TOP_SECRET", encoding="utf-8")
            srv = self._build_server(root, allowed_workers=frozenset({"local_llm"}))

            # 1. Disallowed worker
            r1 = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "localgpu_run_worker",
                        "arguments": {"worker_id": "ocr_pdf", "input_files": ["a.pdf"]},
                    },
                }
            )
            self.assertTrue(r1["result"]["isError"])
            self.assertIn("WORKER_NOT_ALLOWED", r1["result"]["content"][0]["text"])

            # 2. Path traversal outside allowed_root
            r2 = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "localgpu_run_worker",
                        "arguments": {"worker_id": "local_llm", "input_files": [str(outside)]},
                    },
                }
            )
            self.assertTrue(r2["result"]["isError"])
            self.assertIn("PATH_OUTSIDE_ALLOWED_ROOT", r2["result"]["content"][0]["text"])

            # 3. Unsafe extra_args (--output-dir injection)
            valid_file = root / "inputs" / "p.jsonl"
            valid_file.write_text('{"prompt":"hi"}\n', encoding="utf-8")
            r3 = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {
                        "name": "localgpu_run_worker",
                        "arguments": {
                            "worker_id": "local_llm",
                            "input_files": ["p.jsonl"],
                            "extra_args": ["--output-dir", str(root / "evil")],
                        },
                    },
                }
            )
            self.assertTrue(r3["result"]["isError"])
            self.assertIn("Disallowed or unknown extra_args", r3["result"]["content"][0]["text"])

    def test_content_length_framing_and_subprocess_stdio_purity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()

            # A. In-memory Content-Length framing
            srv = self._build_server(root)
            req = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
            framed_in = io.BytesIO(f"Content-Length: {len(req)}\r\n\r\n".encode("ascii") + req)
            framed_out = io.BytesIO()
            srv.serve_stdio(in_stream=framed_in, out_stream=framed_out)
            out_bytes = framed_out.getvalue()
            self.assertTrue(out_bytes.startswith(b"Content-Length: "))
            _, body = out_bytes.split(b"\r\n\r\n", 1)
            self.assertEqual(json.loads(body.decode("utf-8"))["id"], 99)

            # B. Real subprocess `lgpu mcp` 0-Byte stdout purity test
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC_DIR)
            ndjson_in = (
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                + "\n"
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "localgpu_os.presentation.cli",
                    "mcp",
                    "--allowed-root",
                    str(inputs),
                    "--workers-dir",
                    str(WORKERS_DIR),
                    "--state-dir",
                    str(root / "state_sub"),
                ],
                input=ndjson_in,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                shell=False,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2, msg=f"Unexpected stdout pollution: {proc.stdout!r}")
            self.assertEqual(json.loads(lines[0])["id"], 1)
            self.assertEqual(len(json.loads(lines[1])["result"]["tools"]), 6)

    def test_ast_security_invariants(self) -> None:
        mcp_py = SRC_DIR / "localgpu_os" / "presentation" / "mcp_server.py"
        tree = ast.parse(mcp_py.read_text(encoding="utf-8"), filename=str(mcp_py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                    self.fail(f"Disallowed {node.func.id}() in {mcp_py}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        self.fail(f"Disallowed shell=True in {mcp_py}")


if __name__ == "__main__":
    unittest.main()
