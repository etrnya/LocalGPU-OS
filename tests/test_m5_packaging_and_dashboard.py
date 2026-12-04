"""Tests for M5 Open-Source Packaging, Worker Installer, CI Workflow, and Web Dashboard."""

from __future__ import annotations

import ast
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.parse import urlparse

from localgpu_os import __version__
from localgpu_os.application.api_service import LocalApiConfig, LocalApiService
from localgpu_os.application.worker_installer import (
    WorkerInstallerService,
    parse_active_requirements,
)
from localgpu_os.domain.worker import WorkerManifestInvalidError
from localgpu_os.presentation.http_api import (
    LocalHttpApiConfig,
    LocalHttpApiServer,
    load_dashboard_html,
)
from localgpu_os.sdk import LocalGpuClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urlparse(base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, body
    finally:
        conn.close()


class TestM5PackagingAndWorkerInstaller(unittest.TestCase):
    def test_pyproject_and_ci_workflow_metadata(self) -> None:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "localgpu-os"', pyproject)
        self.assertIn(f'version = "{__version__}"', pyproject)
        self.assertIn('lgpu = "localgpu_os.presentation.cli:main"', pyproject)
        self.assertIn("presentation/*.html", pyproject)

        ci_file = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_file.is_file(), "CI workflow file must exist")
        ci_text = ci_file.read_text(encoding="utf-8")
        self.assertIn("contents: read", ci_text)
        self.assertIn("ubuntu-latest", ci_text)
        self.assertIn("windows-latest", ci_text)
        self.assertIn("unittest discover", ci_text)

    def test_parse_active_requirements_skips_comments_and_blanks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req = Path(tmp) / "requirements.txt"
            req.write_text("# comment\n\n  # indented\nnumpy>=1.26\n", encoding="utf-8")
            self.assertEqual(parse_active_requirements(req), ["numpy>=1.26"])

    def test_worker_installer_dry_run_and_real_venv_skip_pip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workers_dir = Path(tmp) / "workers"
            wdir = workers_dir / "mini_demo"
            wdir.mkdir(parents=True)
            (wdir / "worker.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "worker_id": "mini_demo",
                        "name": "Mini Demo Worker",
                        "version": "1.0.0",
                        "entrypoint": {"module": "mini_demo_worker", "args": []},
                        "network_policy": "RUNTIME_OFFLINE",
                        "resources": [{"resource_class": "CPU_COMPUTE", "amount": 1, "unit": "slot"}],
                        "fallback_policy": {
                            "cpu_supported": True,
                            "cpu_backend": "cpu_int8",
                            "max_cpu_threads": 2,
                            "max_system_memory_mib": 1024,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (wdir / "requirements.txt").write_text("# zero deps\n", encoding="utf-8")

            installer = WorkerInstallerService(workers_dir=workers_dir)

            dry = installer.install_worker("mini_demo", skip_pip=True, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertFalse((wdir / ".venv").exists())

            real = installer.install_worker("mini_demo", skip_pip=True, dry_run=False)
            self.assertTrue(real.venv_created)
            self.assertFalse(real.pip_installed)
            self.assertTrue(Path(real.venv_python).is_file())

            with self.assertRaises(WorkerManifestInvalidError):
                installer.install_worker("../escape", skip_pip=True, dry_run=True)

    def test_ast_zero_shell_true_and_eval_in_new_modules(self) -> None:
        targets = [
            REPO_ROOT / "src" / "localgpu_os" / "application" / "worker_installer.py",
            REPO_ROOT / "src" / "localgpu_os" / "presentation" / "http_api.py",
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, ("eval", "exec"))
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                            self.assertNotEqual(kw.value.value, True)


class TestM5LocalWebDashboard(unittest.TestCase):
    def test_dashboard_html_security_invariants(self) -> None:
        html = load_dashboard_html().decode("utf-8")
        self.assertIn("LocalGPU-OS Monitor", html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_dashboard_routes_headers_runs_list_and_same_origin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowed_root = root / "inputs"
            allowed_root.mkdir()
            workers_dir = root / "workers"
            workers_dir.mkdir()
            token = "test_dashboard_secret_token_123456"

            client = LocalGpuClient(workers_dir=workers_dir, state_dir=root / "state")
            service = LocalApiService(
                client=client,
                config=LocalApiConfig(
                    allowed_root=allowed_root,
                    output_root=root / "outputs",
                ),
            )
            server = LocalHttpApiServer(
                api_service=service,
                config=LocalHttpApiConfig(
                    host="127.0.0.1",
                    port=0,
                    bearer_token=token,
                ),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path in ("/", "/dashboard"):
                    status, hdrs, body = _http_request(server.base_url, "GET", path)
                    self.assertEqual(status, 200)
                    self.assertIn("text/html", hdrs.get("content-type", ""))
                    self.assertEqual(hdrs.get("x-frame-options"), "DENY")
                    self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
                    self.assertEqual(hdrs.get("cache-control"), "no-store")
                    self.assertEqual(hdrs.get("referrer-policy"), "no-referrer")
                    self.assertIn("connect-src 'self'", hdrs.get("content-security-policy", ""))
                    self.assertNotIn(token.encode("utf-8"), body)

                # GET /api/v1/runs requires Bearer token
                status, _, _ = _http_request(server.base_url, "GET", "/api/v1/runs")
                self.assertEqual(status, 401)

                # Authorized same-origin GET /api/v1/runs succeeds
                auth_hdrs = {
                    "Authorization": f"Bearer {token}",
                    "Origin": server.base_url,
                }
                status, _, body = _http_request(server.base_url, "GET", "/api/v1/runs", headers=auth_hdrs)
                self.assertEqual(status, 200)
                payload = json.loads(body.decode("utf-8"))
                self.assertEqual(payload.get("schema_version"), "1.0")
                self.assertEqual(payload.get("runs"), [])

                # Cross-origin still blocked -> 403
                evil_hdrs = {
                    "Authorization": f"Bearer {token}",
                    "Origin": "https://evil.example",
                }
                status, _, _ = _http_request(server.base_url, "GET", "/api/v1/runs", headers=evil_hdrs)
                self.assertEqual(status, 403)
            finally:
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
