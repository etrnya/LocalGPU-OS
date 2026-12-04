"""CLI entrypoint for LocalGPU-OS (`lgpu`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
from typing import Sequence
import webbrowser

from localgpu_os.application.api_service import LocalApiConfig, LocalApiService
from localgpu_os.application.doctor_service import DoctorService
from localgpu_os.application.status_service import StatusReport, StatusService
from localgpu_os.application.worker_installer import WorkerInstallerService
from localgpu_os.domain.hardware import DoctorReport
from localgpu_os.domain.worker import WorkerRunResult
from localgpu_os.presentation.http_api import LocalHttpApiConfig, LocalHttpApiServer
from localgpu_os.presentation.mcp_server import LocalMcpServer
from localgpu_os.sdk import LocalGpuClient


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def format_doctor_human(report: DoctorReport) -> str:
    d = report.profile
    s = report.snapshot
    p = report.decision

    lines = [
        f"LocalGPU-OS Doctor (schema v{report.schema_version})",
        "=" * 52,
        f"Device          : {d.device_name} ({d.vendor}, {d.device_id})",
        f"Architecture    : {d.architecture or 'UNKNOWN'} (CC {d.compute_capability or 'N/A'})",
        f"Driver Version  : {d.driver_version or 'N/A'}",
        f"Total VRAM      : {f'{d.total_vram_mib} MiB' if d.total_vram_mib is not None else 'N/A'}",
        f"Free VRAM       : {f'{s.available_vram_mib} MiB' if s.available_vram_mib is not None else 'UNAVAILABLE'}",
        f"Admission VRAM  : {p.vram_admission_mib} MiB (safety margin: {p.vram_safety_mib} MiB)",
        f"Temperature     : {f'{s.temperature_c} C' if s.temperature_c is not None else 'N/A'} ({p.thermal_state.value})",
        f"NVENC Support   : {d.nvenc_supported}",
        "-" * 52,
        f"Policy Tier     : {p.tier.value}",
        f"Backend         : {p.recommended_backend.value}",
        f"GPU Admission   : {'ALLOWED' if p.gpu_admission_allowed else 'DENIED'}",
    ]
    if p.error_codes:
        lines.append(f"Error Codes     : {', '.join(e.value for e in p.error_codes)}")
    if p.warnings:
        lines.append("Warnings:")
        for w in p.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def format_status_human(report: StatusReport) -> str:
    d = report.profile
    s = report.snapshot
    lines = [
        f"LocalGPU-OS Status (schema v{report.schema_version})",
        "=" * 52,
        f"Device          : {d.device_name} ({d.vendor}, {d.device_id})",
        f"Free VRAM       : {f'{s.available_vram_mib} MiB' if s.available_vram_mib is not None else 'UNAVAILABLE'}",
        f"Pending VRAM    : {report.vram_pending_mib} MiB",
        f"Safety Margin   : {report.vram_safety_mib} MiB",
        f"Admission VRAM  : {report.vram_admission_mib} MiB",
        f"Temperature     : {f'{s.temperature_c} C' if s.temperature_c is not None else 'N/A'} ({report.thermal_state.value})",
        "-" * 52,
        f"Registry Gen    : {report.registry_generation}",
        f"Active Leases   : {len(report.active_leases)}",
    ]
    for lease in report.active_leases:
        lines.append(
            f"  - {lease['lease_id']} (gen={lease['lease_generation']}, "
            f"owner={lease['owner_id']}, state={lease['reservation_state']}, "
            f"vram={lease['reserved_vram_mib']} MiB, confirmed={lease['vram_observed_confirmed']})"
        )
    if report.error_codes:
        lines.append(f"Error Codes     : {', '.join(e.value for e in report.error_codes)}")
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def format_run_human(result: WorkerRunResult) -> str:
    lines = [
        f"LocalGPU-OS Worker Run (schema v{result.schema_version})",
        "=" * 52,
        f"Run ID          : {result.run_id}",
        f"Worker ID       : {result.worker_id}",
        f"Status          : {result.status}",
        f"Exit Code       : {result.exit_code if result.exit_code is not None else 'N/A'}",
        f"Lease           : {result.lease_id or 'NONE'} (gen={result.lease_generation if result.lease_generation is not None else 'N/A'})",
        f"Network Policy  : {result.network_policy.value}",
        f"CPU Fallback    : {result.used_cpu_fallback}",
        f"Forced Kill     : {result.forced_kill} (VRAM reprobed: {result.post_kill_vram_reprobed})",
    ]
    if result.error_codes:
        lines.append(f"Error Codes     : {', '.join(e.value for e in result.error_codes)}")
    if result.warnings:
        lines.append("Warnings:")
        for w in result.warnings:
            lines.append(f"  - {w}")
    if result.output_data is not None:
        lines.append(f"Output Data     : {json.dumps(result.output_data, ensure_ascii=False)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lgpu",
        description="LocalGPU-OS: Local Compute Resource Arbitration Layer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="Inspect local GPU hardware and dynamic policy")
    doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON snapshot")
    doc.add_argument("--device", type=int, default=0, help="Target NVIDIA GPU index (default: 0)")

    st = sub.add_parser("status", help="Inspect live VRAM-Gate arbitration state and leases")
    st.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON status report")
    st.add_argument("--device", type=int, default=0, help="Target NVIDIA GPU index (default: 0)")
    st.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override state directory containing registry.lock and leases.json",
    )

    run_p = sub.add_parser("run", help="Run an isolated worker under VRAM-Gate arbitration")
    run_p.add_argument("worker_id", help="Registered worker ID under workers/<worker_id>")
    run_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON run result")
    run_p.add_argument("--device", type=int, default=0, help="Target NVIDIA GPU index (default: 0)")
    run_p.add_argument(
        "--workers-dir",
        type=Path,
        default=None,
        help="Override workers root directory (default: ./workers)",
    )
    run_p.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override state directory containing registry.lock and leases.json",
    )
    run_p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Override per-run working directory",
    )
    run_p.add_argument(
        "--input-manifest",
        type=Path,
        default=None,
        help="Path to json_file_manifest input file",
    )
    run_p.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Allowed root directory for json_file_manifest path traversal protection",
    )
    run_p.add_argument(
        "--allow-eviction",
        action="store_true",
        help="Allow external service eviction if VRAM is insufficient",
    )
    run_p.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Allow automatic fallback to CPU_COMPUTE when GPU admission is denied",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Override manifest execution timeout in seconds",
    )

    serve_p = sub.add_parser(
        "serve",
        help="Start LocalGPU-OS local-only secure HTTP API (127.0.0.1 + Bearer Token)",
    )
    serve_p.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Loopback bind host (only 127.0.0.1 or ::1 permitted; default: 127.0.0.1)",
    )
    serve_p.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    serve_p.add_argument(
        "--allowed-root",
        type=Path,
        required=True,
        help="Required allowed root directory for all API input_files",
    )
    serve_p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Controlled root directory for API job outputs (default: <allowed-root>/.lgpu_outputs)",
    )
    serve_p.add_argument(
        "--workers-dir",
        type=Path,
        default=None,
        help="Override workers root directory (default: ./workers)",
    )
    serve_p.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override state directory containing registry.lock and leases.json",
    )
    serve_p.add_argument(
        "--allowed-workers",
        type=str,
        default="",
        help="Comma-separated worker_id allowlist (empty = all registered workers)",
    )
    serve_p.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Explicitly allowed browser Origin (repeatable; wildcard '*' is forbidden)",
    )
    serve_p.add_argument(
        "--token-env",
        type=str,
        default="LOCALGPU_API_TOKEN",
        help="Environment variable name to read Bearer token from (auto-generated if unset)",
    )
    serve_p.add_argument("--device", type=int, default=0, help="Default NVIDIA GPU index (default: 0)")
    serve_p.add_argument(
        "--max-body-bytes",
        type=int,
        default=1024 * 1024,
        help="Maximum HTTP JSON body size in bytes (default: 1048576)",
    )
    serve_p.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Automatically open the local Web Dashboard in the default browser",
    )

    dash_p = sub.add_parser(
        "dashboard",
        help="Start local secure HTTP API and open the live Web Dashboard in one click",
    )
    dash_p.add_argument("--host", type=str, default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    dash_p.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    dash_p.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Allowed root directory (default: current working directory)",
    )
    dash_p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Controlled root directory for API job outputs",
    )
    dash_p.add_argument("--workers-dir", type=Path, default=None, help="Override workers root directory")
    dash_p.add_argument("--state-dir", type=Path, default=None, help="Override state directory")
    dash_p.add_argument("--allowed-workers", type=str, default="", help="Comma-separated worker_id allowlist")
    dash_p.add_argument("--device", type=int, default=0, help="Default NVIDIA GPU index (default: 0)")
    dash_p.add_argument(
        "--no-open",
        action="store_true",
        help="Start the dashboard server without automatically launching a browser tab",
    )

    mcp_p = sub.add_parser(
        "mcp",
        help="Start zero-dependency MCP JSON-RPC 2.0 Stdio server (M4-A)",
    )
    mcp_p.add_argument(
        "--allowed-root",
        type=Path,
        required=True,
        help="Required allowed root directory for all MCP input_files",
    )
    mcp_p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Controlled root directory for MCP job outputs (default: <allowed-root>/.lgpu_outputs)",
    )
    mcp_p.add_argument(
        "--workers-dir",
        type=Path,
        default=None,
        help="Override workers root directory (default: ./workers)",
    )
    mcp_p.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override state directory containing registry.lock and leases.json",
    )
    mcp_p.add_argument(
        "--allowed-workers",
        type=str,
        default="",
        help="Comma-separated worker_id allowlist (empty = all registered workers)",
    )
    mcp_p.add_argument("--device", type=int, default=0, help="Default NVIDIA GPU index (default: 0)")

    inst_p = sub.add_parser(
        "install-worker",
        help="Create isolated .venv and install dependencies for a registered worker",
    )
    inst_p.add_argument(
        "worker_id",
        nargs="?",
        default=None,
        help="Target worker_id (omit when using --all)",
    )
    inst_p.add_argument(
        "--all",
        action="store_true",
        dest="install_all",
        help="Install all registered workers found under --workers-dir",
    )
    inst_p.add_argument(
        "--workers-dir",
        type=Path,
        default=None,
        help="Override workers root directory (default: ./workers)",
    )
    inst_p.add_argument(
        "--skip-pip",
        action="store_true",
        help="Create isolated .venv only without running pip install",
    )
    inst_p.add_argument(
        "--recreate",
        action="store_true",
        help="Remove and recreate existing .venv if already present",
    )
    inst_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned steps without modifying the filesystem",
    )
    inst_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    forwarded_worker_args: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        forwarded_worker_args = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "doctor":
        report = DoctorService().run_doctor(device_index=args.device)
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_doctor_human(report))
        return 0

    if args.command == "status":
        status_report = StatusService(state_dir=args.state_dir).run_status(
            device_index=args.device
        )
        if args.as_json:
            print(json.dumps(status_report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_status_human(status_report))
        return 0

    if args.command == "run":
        client = LocalGpuClient(
            workers_dir=args.workers_dir,
            state_dir=args.state_dir,
        )
        result = client.run_worker(
            worker_id=args.worker_id,
            extra_args=forwarded_worker_args,
            input_manifest=args.input_manifest,
            allowed_root=args.allowed_root,
            work_dir=args.work_dir,
            device_index=args.device,
            allow_eviction=args.allow_eviction,
            allow_cpu_fallback=args.allow_cpu_fallback,
            timeout_seconds=args.timeout,
        )
        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_run_human(result))
        return 0 if result.succeeded else 1

    if args.command in ("serve", "dashboard"):
        is_dashboard = args.command == "dashboard"
        allowed_root = (
            args.allowed_root.resolve()
            if args.allowed_root is not None
            else Path.cwd().resolve()
        )
        allowed_workers = frozenset(
            w.strip() for w in args.allowed_workers.split(",") if w.strip()
        )
        output_root = (
            args.output_root
            if args.output_root is not None
            else (allowed_root / ".lgpu_outputs")
        )
        token_env = getattr(args, "token_env", "LOCALGPU_API_TOKEN")
        token_from_env = os.environ.get(token_env)
        client = LocalGpuClient(
            workers_dir=args.workers_dir,
            state_dir=args.state_dir,
        )
        api_service = LocalApiService(
            client=client,
            config=LocalApiConfig(
                allowed_root=allowed_root,
                output_root=output_root,
                allowed_workers=allowed_workers,
                default_device_index=args.device,
            ),
        )
        server = LocalHttpApiServer(
            api_service=api_service,
            config=LocalHttpApiConfig(
                host=args.host,
                port=args.port,
                bearer_token=token_from_env if token_from_env else None,
                allowed_origins=tuple(getattr(args, "allow_origin", ())),
                max_body_bytes=getattr(args, "max_body_bytes", 1024 * 1024),
            ),
        )
        token_source = f"env:{token_env}" if token_from_env else "ephemeral-random"
        print(
            f"[LocalGPU-OS] Secure HTTP API listening on {server.base_url} "
            f"(auth={token_source}, allowed_root={allowed_root})",
            file=sys.stderr,
        )
        print(
            f"[LocalGPU-OS] Local Web Dashboard: {server.base_url}/dashboard",
            file=sys.stderr,
        )
        if not token_from_env:
            print(
                f"[LocalGPU-OS] Ephemeral Bearer Token (keep secret): {server.bearer_token}",
                file=sys.stderr,
            )
        should_open = (not args.no_open) if is_dashboard else bool(args.open_browser)
        if should_open:
            launch_url = f"{server.base_url}/dashboard#token={server.bearer_token}"
            threading.Timer(0.4, lambda: webbrowser.open(launch_url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
        return 0

    if args.command == "mcp":
        allowed_workers = frozenset(
            w.strip() for w in args.allowed_workers.split(",") if w.strip()
        )
        output_root = (
            args.output_root
            if args.output_root is not None
            else (args.allowed_root.resolve() / ".lgpu_outputs")
        )
        client = LocalGpuClient(
            workers_dir=args.workers_dir,
            state_dir=args.state_dir,
        )
        api_service = LocalApiService(
            client=client,
            config=LocalApiConfig(
                allowed_root=args.allowed_root,
                output_root=output_root,
                allowed_workers=allowed_workers,
                default_device_index=args.device,
            ),
        )
        LocalMcpServer(api_service=api_service).serve_stdio()
        return 0

    if args.command == "install-worker":
        if not args.install_all and not args.worker_id:
            parser.error("install-worker requires either <worker_id> or --all.")
        installer = WorkerInstallerService(workers_dir=args.workers_dir)
        if args.install_all:
            results = installer.install_all(
                skip_pip=args.skip_pip,
                recreate=args.recreate,
                dry_run=args.dry_run,
            )
        else:
            results = [
                installer.install_worker(
                    args.worker_id,
                    skip_pip=args.skip_pip,
                    recreate=args.recreate,
                    dry_run=args.dry_run,
                )
            ]
        if args.as_json:
            print(json.dumps({"results": [r.to_dict() for r in results]}, indent=2, ensure_ascii=False))
        else:
            for r in results:
                tag = "[DRY-RUN] " if r.dry_run else ""
                print(f"{tag}Worker '{r.worker_id}' -> {r.venv_python}")
                for step in r.steps:
                    print(f"  - {step}")
                if r.install_model_hint:
                    print(f"  * Optional model download (INSTALL_PHASE): {r.install_model_hint}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
