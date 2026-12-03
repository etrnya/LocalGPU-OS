"""M3-A Offline Local LLM Worker test suite.

Covers:
1. Strict loopback SSRF allowlist (blocks external hosts, non-http, embedded credentials)
2. End-to-end Ollama loopback batch inference + JSON mode + SKIPPED_EMPTY + SHA-256 atomic output
3. End-to-end OpenAI-compatible loopback inference
4. Cooperative 7-step cancellation preserving previously committed valid output directory
5. AST security scan (0 shell=True, 0 eval(), 0 exec())
"""

from __future__ import annotations

import ast
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "workers"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WORKERS_DIR / "local_llm") not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR / "local_llm"))

from local_llm_worker.runner import validate_loopback_endpoint  # noqa: E402
from localgpu_os.domain.enums import ComputeBackend, SensorStatus  # noqa: E402
from localgpu_os.domain.hardware import HardwareProfile, HardwareSnapshot  # noqa: E402
from localgpu_os.infrastructure.clock import SystemClock  # noqa: E402
from localgpu_os.sdk import LocalGpuClient  # noqa: E402


class _FakeDetector:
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
            available_vram_mib=7400,
            external_vram_mib=0,
            temperature_c=45,
            utilization_percent=5,
            sensor_status=SensorStatus.OK,
        )
        return profile, snap


def _start_mock_llm_server(delay_s: float = 0.0) -> tuple[ThreadingHTTPServer, list[dict]]:
    received: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            received.append({"path": self.path, "body": body})
            if delay_s > 0:
                time.sleep(delay_s)

            if self.path == "/api/generate":
                want_json = body.get("format") == "json"
                resp_text = (
                    json.dumps({"ok": True, "echo": body["prompt"]})
                    if want_json
                    else f"Ollama reply: {body['prompt']}"
                )
                payload = {
                    "model": body.get("model", "mock"),
                    "response": resp_text,
                    "done": True,
                    "prompt_eval_count": 12,
                    "eval_count": 18,
                }
            elif self.path == "/v1/chat/completions":
                user_msg = body["messages"][-1]["content"]
                payload = {
                    "id": "chatcmpl-mock",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"OpenAI reply: {user_msg}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 15},
                }
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, received


class TestM3ALocalLlmWorker(unittest.TestCase):
    def test_loopback_ssrf_allowlist(self) -> None:
        self.assertEqual(validate_loopback_endpoint("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        self.assertEqual(validate_loopback_endpoint("http://localhost:8080"), "http://localhost:8080")
        self.assertEqual(validate_loopback_endpoint("http://[::1]:11434"), "http://[::1]:11434")

        for bad in (
            "https://127.0.0.1:11434",
            "http://169.254.169.254/latest/meta-data",
            "http://example.com:11434",
            "http://user:pass@127.0.0.1:11434",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_loopback_endpoint(bad)

    def test_e2e_ollama_batch_and_atomic_output(self) -> None:
        server, received = _start_mock_llm_server()
        port = server.server_address[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs_dir = root / "inputs"
                inputs_dir.mkdir()
                prompts_file = inputs_dir / "prompts.jsonl"
                prompts_file.write_text(
                    "\n".join(
                        [
                            json.dumps({"id": "p1", "prompt": "Hello LocalGPU-OS"}),
                            json.dumps({"id": "p2", "prompt": "Return JSON", "format": "json"}),
                            json.dumps({"id": "p3", "prompt": "   "}),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )
                out_dir = root / "out" / "job_ollama"
                clock = SystemClock()
                client = LocalGpuClient(
                    workers_dir=WORKERS_DIR,
                    state_dir=root / "state",
                    work_root=root / "work",
                    detector=_FakeDetector(clock),
                    clock=clock,
                )
                result = client.run_worker(
                    worker_id="local_llm",
                    input_manifest={"files": [{"path": str(prompts_file)}]},
                    allowed_root=inputs_dir,
                    extra_args=[
                        "--output-dir",
                        str(out_dir),
                        "--job-id",
                        "ollama_test_01",
                        "--backend",
                        "ollama",
                        "--endpoint",
                        f"http://127.0.0.1:{port}",
                        "--model",
                        "qwen2.5:7b-instruct",
                        "--keep-alive",
                        "0",
                    ],
                )
                self.assertEqual(result.status, "SUCCEEDED", msg=f"stderr={result.stderr} warnings={result.warnings}")
                self.assertEqual(len(received), 2)
                self.assertEqual(received[0]["body"]["keep_alive"], "0")
                self.assertEqual(received[1]["body"]["format"], "json")

                results_lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(results_lines), 3)
                r0, r1, r2 = [json.loads(x) for x in results_lines]
                self.assertEqual(r0["status"], "SUCCEEDED")
                self.assertIn("Ollama reply: Hello LocalGPU-OS", r0["response_text"])
                self.assertEqual(r1["parsed_json"]["ok"], True)
                self.assertEqual(r2["status"], "SKIPPED_EMPTY")

                meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
                actual_sha = hashlib.sha256((out_dir / "results.jsonl").read_bytes()).hexdigest()
                self.assertEqual(meta["artifacts"]["results_jsonl"]["sha256"], actual_sha)
        finally:
            server.shutdown()
            server.server_close()

    def test_e2e_openai_compat_backend(self) -> None:
        server, received = _start_mock_llm_server()
        port = server.server_address[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs_dir = root / "inputs"
                inputs_dir.mkdir()
                prompts_file = inputs_dir / "batch.json"
                prompts_file.write_text(
                    json.dumps([{"id": "c1", "prompt": "Ping llama-server", "system": "Be brief"}]),
                    encoding="utf-8",
                )
                out_dir = root / "out" / "job_oai"
                clock = SystemClock()
                client = LocalGpuClient(
                    workers_dir=WORKERS_DIR,
                    state_dir=root / "state",
                    work_root=root / "work",
                    detector=_FakeDetector(clock),
                    clock=clock,
                )
                result = client.run_worker(
                    worker_id="local_llm",
                    input_manifest={"files": [{"path": str(prompts_file)}]},
                    allowed_root=inputs_dir,
                    extra_args=[
                        "--output-dir",
                        str(out_dir),
                        "--job-id",
                        "oai_test_01",
                        "--backend",
                        "openai_compat",
                        "--endpoint",
                        f"http://127.0.0.1:{port}",
                        "--model",
                        "local-qwen",
                    ],
                )
                self.assertEqual(result.status, "SUCCEEDED", msg=f"stderr={result.stderr} warnings={result.warnings}")
                self.assertEqual(received[0]["path"], "/v1/chat/completions")
                rec = json.loads((out_dir / "results.jsonl").read_text(encoding="utf-8").strip())
                self.assertEqual(rec["response_text"], "OpenAI reply: Ping llama-server")
        finally:
            server.shutdown()
            server.server_close()

    def test_cooperative_cancel_preserves_existing_output(self) -> None:
        server, _ = _start_mock_llm_server(delay_s=0.35)
        port = server.server_address[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs_dir = root / "inputs"
                inputs_dir.mkdir()
                prompts_file = inputs_dir / "slow.jsonl"
                prompts_file.write_text(
                    "\n".join(json.dumps({"id": f"i{i}", "prompt": f"Prompt {i}"}) for i in range(6)) + "\n",
                    encoding="utf-8",
                )
                out_dir = root / "out" / "preserved"
                out_dir.mkdir(parents=True)
                sentinel = out_dir / "sentinel.txt"
                sentinel.write_text("KEEP_ME_SAFE", encoding="utf-8")

                cancel_event = threading.Event()
                timer = threading.Timer(0.5, cancel_event.set)
                timer.start()
                try:
                    clock = SystemClock()
                    client = LocalGpuClient(
                        workers_dir=WORKERS_DIR,
                        state_dir=root / "state",
                        work_root=root / "work",
                        detector=_FakeDetector(clock),
                        clock=clock,
                    )
                    result = client.run_worker(
                        worker_id="local_llm",
                        input_manifest={"files": [{"path": str(prompts_file)}]},
                        allowed_root=inputs_dir,
                        cancel_event=cancel_event,
                        extra_args=[
                            "--output-dir",
                            str(out_dir),
                            "--endpoint",
                            f"http://127.0.0.1:{port}",
                        ],
                    )
                finally:
                    timer.cancel()

                self.assertEqual(result.status, "CANCELLED")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "KEEP_ME_SAFE")
        finally:
            server.shutdown()
            server.server_close()

    def test_ast_security_invariants(self) -> None:
        for py_file in (WORKERS_DIR / "local_llm" / "local_llm_worker").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                        self.fail(f"Disallowed {node.func.id}() in {py_file}")
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            self.fail(f"Disallowed shell=True in {py_file}")


if __name__ == "__main__":
    unittest.main()
