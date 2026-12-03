"""M2-C Local Secure HTTP API Test Suite (H1 through H6).

Validates:
- H1: Loopback-only bind enforcement (0.0.0.0 / LAN IP rejected), weak token & wildcard Origin rejected
- H2: Bearer Token authentication (/health minimal unauth, missing/wrong token 401, valid token 200)
- H3: Host DNS rebinding defense (evil Host -> 403) and explicit Origin allowlist / OPTIONS CORS preflight
- H4: Abuse defenses (413 oversized body, 415 non-JSON, 403 disallowed worker, 400 --output-dir injection, ../ traversal)
- H5: End-to-end async POST /api/v1/runs -> GET /api/v1/runs/<id> completion
- H6: End-to-end POST /api/v1/runs/<id>/cancel cooperative 7-step cancel -> CANCELLED
"""

from __future__ import annotations

from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

from localgpu_os import (
    LocalApiConfig,
    LocalApiService,
    LocalGpuClient,
    LocalHttpApiConfig,
    LocalHttpApiServer,
)


def _create_mini_worker(workers_dir: Path, worker_id: str, script_body: str) -> None:
    """Create a tiny valid isolated worker pointing its .venv Python to current interpreter."""
    wdir = workers_dir / worker_id
    pkg = wdir / f"{worker_id}_mod"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(script_body, encoding="utf-8")

    # Point .venv Python directly via thin launcher or copy/link depending on OS
    if os.name == "nt":
        venv_scripts = wdir / ".venv" / "Scripts"
        venv_scripts.mkdir(parents=True, exist_ok=True)
        # Create a real minimal venv without pip (~0.2s) so Windows .venv python.exe works natively
        py_dest = venv_scripts / "python.exe"
        if not py_dest.exists():
            # Use stdlib venv --without-pip for a real isolated python.exe
            import venv

            venv.create(wdir / ".venv", with_pip=False, symlinks=False)
    else:
        import venv

        venv.create(wdir / ".venv", with_pip=False, symlinks=True)

    manifest = {
        "schema_version": "1.0",
        "worker_id": worker_id,
        "name": f"Mini Test Worker ({worker_id})",
        "version": "1.0.0",
        "entrypoint": {"module": f"{worker_id}_mod", "args": []},
        "resources": [
            {"resource_class": "CPU_COMPUTE", "amount": 1, "unit": "threads", "exclusive": False}
        ],
        "fallback_policy": {
            "cpu_supported": True,
            "cpu_backend": "cpu_int8",
            "max_cpu_threads": 1,
            "max_system_memory_mib": 256,
        },
        "network_policy": "RUNTIME_OFFLINE",
        "cancel_grace_seconds": 3.0,
        "timeout_seconds": 30.0,
        "poll_interval_seconds": 0.1,
        "concurrency_limit": 2,
        "file_limits": {
            "max_file_size_bytes": 1048576,
            "min_free_disk_mib": 16,
            "allow_base64_payload": False,
        },
    }
    (wdir / "worker.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], dict[str, object]]:
    conn = HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed: dict[str, object] = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


class TestM2CLocalHttpApi(unittest.TestCase):
    """Comprehensive security and E2E tests for M2-C Local Secure HTTP API."""

    def test_h1_loopback_only_bind_and_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            LocalHttpApiConfig(host="0.0.0.0", port=0)
        with self.assertRaises(ValueError):
            LocalHttpApiConfig(host="192.168.1.50", port=0)
        with self.assertRaises(ValueError):
            LocalHttpApiConfig(host="127.0.0.1", port=0, bearer_token="short")
        with self.assertRaises(ValueError):
            LocalHttpApiConfig(host="127.0.0.1", port=0, allowed_origins=("*",))
        # Valid config succeeds
        cfg = LocalHttpApiConfig(
            host="127.0.0.1",
            port=0,
            bearer_token="secure_test_token_12345678",
            allowed_origins=("http://localhost:3000",),
        )
        self.assertEqual(cfg.host, "127.0.0.1")

    def test_h2_h3_h4_security_controls_auth_host_origin_and_abuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workers_dir = root / "workers"
            workers_dir.mkdir()
            allowed_root = root / "inputs"
            allowed_root.mkdir()
            outside_file = root / "secret.txt"
            outside_file.write_text("top secret", encoding="utf-8")
            valid_file = allowed_root / "doc.txt"
            valid_file.write_text("hello", encoding="utf-8")

            _create_mini_worker(
                workers_dir,
                "echo_ok",
                "from localgpu_os.sdk import WorkerContext\n"
                "ctx = WorkerContext.from_env()\n"
                "ctx.write_result({'status': 'SUCCEEDED', 'echo': True})\n",
            )

            client = LocalGpuClient(workers_dir=workers_dir, state_dir=root / "state")
            service = LocalApiService(
                client=client,
                config=LocalApiConfig(
                    allowed_root=allowed_root,
                    output_root=root / "outputs",
                    allowed_workers=frozenset({"echo_ok"}),
                ),
            )
            token = "m2c_super_secret_token_9876543210"
            cfg = LocalHttpApiConfig(
                host="127.0.0.1",
                port=0,
                bearer_token=token,
                allowed_origins=("http://localhost:5173",),
                max_body_bytes=2048,
            )

            with LocalHttpApiServer(service, cfg) as srv:
                auth_hdr = {"Authorization": f"Bearer {token}"}

                # H2: /health requires no token and reveals minimal info + security headers
                st, hdrs, data = _http_request("127.0.0.1", srv.port, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertEqual(data, {"status": "ok", "service": "localgpu-os"})
                self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
                self.assertEqual(hdrs.get("cache-control"), "no-store")
                self.assertEqual(hdrs.get("x-frame-options"), "DENY")

                # H2: Missing / wrong token -> 401
                st, _, _ = _http_request("127.0.0.1", srv.port, "GET", "/api/v1/workers")
                self.assertEqual(st, 401)
                st, _, _ = _http_request(
                    "127.0.0.1", srv.port, "GET", "/api/v1/workers",
                    headers={"Authorization": "Bearer wrong_token_0000000000"},
                )
                self.assertEqual(st, 401)

                # H2: Valid token -> 200 on doctor, status, workers
                for ep in ("/api/v1/doctor", "/api/v1/status", "/api/v1/workers"):
                    st, _, payload = _http_request("127.0.0.1", srv.port, "GET", ep, headers=auth_hdr)
                    self.assertEqual(st, 200, msg=f"{ep} failed: {payload}")
                self.assertEqual(len(payload["workers"]), 1)  # type: ignore[arg-type]

                # H3: DNS Rebinding Host header blocked -> 403
                st, _, data = _http_request(
                    "127.0.0.1", srv.port, "GET", "/health",
                    headers={"Host": "evil.attacker.com"},
                )
                self.assertEqual(st, 403)
                self.assertEqual(data.get("error"), "FORBIDDEN_HOST")

                # H3: Unauthorized Origin blocked -> 403
                st, _, data = _http_request(
                    "127.0.0.1", srv.port, "GET", "/api/v1/workers",
                    headers={**auth_hdr, "Origin": "https://evil.example"},
                )
                self.assertEqual(st, 403)
                self.assertEqual(data.get("error"), "FORBIDDEN_ORIGIN")

                # H3: Authorized Origin passes OPTIONS preflight & GET with Vary: Origin
                st, hdrs, _ = _http_request(
                    "127.0.0.1", srv.port, "OPTIONS", "/api/v1/runs",
                    headers={"Origin": "http://localhost:5173"},
                )
                self.assertEqual(st, 204)
                self.assertEqual(hdrs.get("access-control-allow-origin"), "http://localhost:5173")
                self.assertEqual(hdrs.get("vary"), "Origin")

                # H4: Non-JSON Content-Type -> 415
                st, _, _ = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers={**auth_hdr, "Content-Type": "text/plain"},
                    body=b"hello",
                )
                self.assertEqual(st, 415)

                # H4: Oversized body -> 413
                st, _, _ = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                    body=b" " * 3000,
                )
                self.assertEqual(st, 413)

                # H4: Disallowed worker -> 403
                st, _, data = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                    body=json.dumps({"worker_id": "other_worker", "input_files": [str(valid_file)]}).encode(),
                )
                self.assertEqual(st, 403)
                self.assertEqual(data.get("error"), "WORKER_NOT_ALLOWED")

                # H4: Disallowed extra_args (--output-dir injection) -> 400
                st, _, _ = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                    body=json.dumps(
                        {
                            "worker_id": "echo_ok",
                            "input_files": [str(valid_file)],
                            "extra_args": ["--output-dir", str(root)],
                        }
                    ).encode(),
                )
                self.assertEqual(st, 400)

                # H4: Path traversal outside allowed_root -> 403
                st, _, data = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                    body=json.dumps(
                        {"worker_id": "echo_ok", "input_files": [str(outside_file)]}
                    ).encode(),
                )
                self.assertEqual(st, 403)
                self.assertEqual(data.get("error"), "PATH_OUTSIDE_ALLOWED_ROOT")

    def test_h5_h6_async_run_completion_and_cooperative_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workers_dir = root / "workers"
            workers_dir.mkdir()
            allowed_root = root / "inputs"
            allowed_root.mkdir()
            doc = allowed_root / "note.txt"
            doc.write_text("localgpu api test", encoding="utf-8")

            # Fast worker (H5)
            _create_mini_worker(
                workers_dir,
                "fast_ok",
                "import argparse\n"
                "from localgpu_os.sdk import WorkerContext\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--output-dir')\n"
                "p.add_argument('--job-id')\n"
                "p.add_argument('--batch-size', default='8')\n"
                "args = p.parse_args()\n"
                "ctx = WorkerContext.from_env()\n"
                "m = ctx.load_input_manifest()\n"
                "ctx.write_result({'status': 'SUCCEEDED', 'files': len(m['files']), 'batch_size': args.batch_size})\n",
            )

            # Slow cancellable worker (H6)
            _create_mini_worker(
                workers_dir,
                "slow_cancel",
                "import argparse, time\n"
                "from localgpu_os.sdk import WorkerContext\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--output-dir')\n"
                "p.add_argument('--job-id')\n"
                "p.parse_args()\n"
                "ctx = WorkerContext.from_env()\n"
                "for _ in range(100):\n"
                "    sig = ctx.check_cancelled()\n"
                "    if sig is not None:\n"
                "        ctx.cleanup_temp_dir()\n"
                "        ctx.release_lease()\n"
                "        ctx.write_cancelled({'reason': sig.reason})\n"
                "        raise SystemExit(0)\n"
                "    time.sleep(0.05)\n"
                "ctx.write_result({'status': 'SUCCEEDED'})\n",
            )

            client = LocalGpuClient(workers_dir=workers_dir, state_dir=root / "state")
            service = LocalApiService(
                client=client,
                config=LocalApiConfig(
                    allowed_root=allowed_root,
                    output_root=root / "outputs",
                ),
            )
            cfg = LocalHttpApiConfig(host="127.0.0.1", port=0)

            with LocalHttpApiServer(service, cfg) as srv:
                auth_hdr = {
                    "Authorization": f"Bearer {srv.bearer_token}",
                    "Content-Type": "application/json",
                }

                # H5: Submit fast_ok and poll to SUCCEEDED
                st, _, created = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers=auth_hdr,
                    body=json.dumps(
                        {
                            "worker_id": "fast_ok",
                            "input_files": ["note.txt"],
                            "extra_args": ["--batch-size", "4"],
                        }
                    ).encode(),
                )
                self.assertEqual(st, 202)
                run_id = str(created["run_id"])

                final_rec: dict[str, object] = {}
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    st, _, final_rec = _http_request(
                        "127.0.0.1", srv.port, "GET", f"/api/v1/runs/{run_id}",
                        headers={"Authorization": f"Bearer {srv.bearer_token}"},
                    )
                    self.assertEqual(st, 200)
                    if final_rec["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                        break
                    time.sleep(0.1)

                self.assertEqual(final_rec.get("status"), "SUCCEEDED", msg=f"Unexpected: {final_rec}")
                res_obj = final_rec["result"]
                assert isinstance(res_obj, dict)
                self.assertEqual(res_obj["output_data"]["batch_size"], "4")

                # H6: Submit slow_cancel and trigger HTTP cancel
                st, _, created2 = _http_request(
                    "127.0.0.1", srv.port, "POST", "/api/v1/runs",
                    headers=auth_hdr,
                    body=json.dumps({"worker_id": "slow_cancel", "input_files": ["note.txt"]}).encode(),
                )
                self.assertEqual(st, 202)
                run_id2 = str(created2["run_id"])
                time.sleep(0.3)

                st, _, cancel_ack = _http_request(
                    "127.0.0.1", srv.port, "POST", f"/api/v1/runs/{run_id2}/cancel",
                    headers={"Authorization": f"Bearer {srv.bearer_token}"},
                )
                self.assertEqual(st, 202)
                self.assertTrue(cancel_ack.get("cancel_requested"))

                final_cancel: dict[str, object] = {}
                deadline2 = time.monotonic() + 15.0
                while time.monotonic() < deadline2:
                    st, _, final_cancel = _http_request(
                        "127.0.0.1", srv.port, "GET", f"/api/v1/runs/{run_id2}",
                        headers={"Authorization": f"Bearer {srv.bearer_token}"},
                    )
                    self.assertEqual(st, 200)
                    if final_cancel["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                        break
                    time.sleep(0.1)

                self.assertEqual(final_cancel.get("status"), "CANCELLED", msg=f"Unexpected: {final_cancel}")


if __name__ == "__main__":
    unittest.main()
