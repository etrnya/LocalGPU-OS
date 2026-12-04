"""Application-layer isolated worker environment installer (`lgpu install-worker`).

Strictly standard-library only (Core OS zero-heavy-dependency invariant):
- Validates target worker via `WorkerRegistry` (blocks path traversal / invalid manifests).
- Creates an isolated `.venv` inside `workers/<worker_id>/.venv` using `sys.executable -m venv`.
- Installs non-comment packages from `requirements.txt` unless `--skip-pip` is passed.
- Never invokes `shell=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from localgpu_os.infrastructure.worker_registry import WorkerRegistry


@dataclass(frozen=True)
class WorkerInstallResult:
    worker_id: str
    worker_dir: str
    venv_python: str
    venv_created: bool
    pip_installed: bool
    dry_run: bool
    requirements_count: int
    steps: tuple[str, ...]
    install_model_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "worker_dir": self.worker_dir,
            "venv_python": self.venv_python,
            "venv_created": self.venv_created,
            "pip_installed": self.pip_installed,
            "dry_run": self.dry_run,
            "requirements_count": self.requirements_count,
            "steps": list(self.steps),
            "install_model_hint": self.install_model_hint,
        }


def parse_active_requirements(req_file: Path) -> list[str]:
    """Return non-empty, non-comment requirement lines from a requirements.txt file."""
    if not req_file.is_file():
        return []
    lines: list[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return lines


class WorkerInstallerService:
    """Provision isolated `.venv` environments for registered LocalGPU-OS workers."""

    def __init__(
        self,
        workers_dir: Path | None = None,
        *,
        python_executable: str | None = None,
    ) -> None:
        self._registry = WorkerRegistry(workers_dir=workers_dir)
        self._python = python_executable or sys.executable

    def _venv_python_path(self, worker_dir: Path) -> Path:
        if sys.platform == "win32":
            return worker_dir / ".venv" / "Scripts" / "python.exe"
        return worker_dir / ".venv" / "bin" / "python"

    def install_worker(
        self,
        worker_id: str,
        *,
        skip_pip: bool = False,
        recreate: bool = False,
        dry_run: bool = False,
    ) -> WorkerInstallResult:
        # Validate worker_id and worker.json through WorkerRegistry first.
        manifest = self._registry.load_manifest(worker_id)
        worker_dir = (self._registry.workers_dir / manifest.worker_id).resolve()
        venv_dir = worker_dir / ".venv"
        venv_python = self._venv_python_path(worker_dir)
        req_file = worker_dir / "requirements.txt"
        active_reqs = parse_active_requirements(req_file)
        install_model_script = worker_dir / "install_model.py"
        model_hint = (
            f"{venv_python} {install_model_script}" if install_model_script.is_file() else None
        )

        steps: list[str] = []
        venv_created = False
        pip_installed = False

        if recreate and venv_dir.exists():
            steps.append(f"remove existing venv: {venv_dir}")
            if not dry_run:
                shutil.rmtree(venv_dir)

        if not venv_python.is_file():
            steps.append(f"create isolated venv: {venv_dir}")
            if not dry_run:
                cmd = [self._python, "-m", "venv"]
                if skip_pip or not active_reqs:
                    cmd.append("--without-pip")
                cmd.append(str(venv_dir))
                subprocess.run(cmd, check=True)
            venv_created = True
        else:
            steps.append(f"reuse existing venv: {venv_dir}")

        if skip_pip:
            steps.append("skip pip install (--skip-pip)")
        elif not active_reqs:
            steps.append("no active pip requirements (zero-dependency worker)")
        else:
            steps.append(f"install {len(active_reqs)} requirement(s) from {req_file.name}")
            if not dry_run:
                subprocess.run(
                    [str(venv_python), "-m", "pip", "install", "-r", str(req_file)],
                    cwd=str(worker_dir),
                    check=True,
                )
            pip_installed = True

        return WorkerInstallResult(
            worker_id=manifest.worker_id,
            worker_dir=str(worker_dir),
            venv_python=str(venv_python),
            venv_created=venv_created,
            pip_installed=pip_installed,
            dry_run=dry_run,
            requirements_count=len(active_reqs),
            steps=tuple(steps),
            install_model_hint=model_hint,
        )

    def install_all(
        self,
        *,
        skip_pip: bool = False,
        recreate: bool = False,
        dry_run: bool = False,
    ) -> list[WorkerInstallResult]:
        manifests = self._registry.list_manifests()
        return [
            self.install_worker(
                m.worker_id,
                skip_pip=skip_pip,
                recreate=recreate,
                dry_run=dry_run,
            )
            for m in manifests
        ]
