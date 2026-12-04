"""Application-layer service for LocalGPU-OS M2-C Local Secure HTTP API.

Strictly decoupled from HTTP transport details. Enforces:
- Worker allowlist & manifest discovery
- Controlled allowed_root input path validation
- Strict safe extra_args flag allowlist (blocks --output-dir / --model-dir injection)
- Bounded background execution threads & 7-step cooperative cancel via threading.Event
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Sequence
import uuid

from localgpu_os.domain.worker import WorkerEnvNotInstalledError, WorkerManifestInvalidError
from localgpu_os.sdk import LocalGpuClient


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Strict allowlist of safe worker CLI options that HTTP callers may pass.
# Server always owns --output-dir, --job-id, and --model-dir.
SAFE_VALUE_FLAGS = frozenset(
    {
        "--batch-size",
        "--max-length",
        "--dpi",
        "--review-dpi",
        "--max-review-image-mib",
        "--backend",
        "--model",
        "--temperature",
        "--max-tokens",
        "--keep-alive",
        "--codec",
        "--preset",
        "--cq",
        "--language",
        "--model-size",
    }
)
SAFE_BOOL_FLAGS = frozenset(
    {
        "--split-paragraphs",
        "--export-review-images",
        "--strict-backend",
        "--format-json",
    }
)


class ApiServiceError(Exception):
    """Base error mapped cleanly to HTTP status codes by Presentation layer."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class ApiBadRequestError(ApiServiceError):
    def __init__(self, message: str, code: str = "BAD_REQUEST") -> None:
        super().__init__(400, code, message)


class ApiForbiddenError(ApiServiceError):
    def __init__(self, message: str, code: str = "FORBIDDEN") -> None:
        super().__init__(403, code, message)


class ApiNotFoundError(ApiServiceError):
    def __init__(self, message: str, code: str = "NOT_FOUND") -> None:
        super().__init__(404, code, message)


class ApiTooManyRequestsError(ApiServiceError):
    def __init__(self, message: str, code: str = "TOO_MANY_CONCURRENT_RUNS") -> None:
        super().__init__(429, code, message)


@dataclass(frozen=True)
class LocalApiConfig:
    allowed_root: Path
    output_root: Path
    allowed_workers: frozenset[str] = frozenset()
    max_concurrent_runs: int = 4
    max_stored_runs: int = 200
    default_device_index: int = 0

    def __post_init__(self) -> None:
        if self.max_concurrent_runs < 1:
            raise ValueError("max_concurrent_runs must be >= 1.")
        if self.max_stored_runs < 1:
            raise ValueError("max_stored_runs must be >= 1.")


@dataclass
class RunRecord:
    run_id: str
    worker_id: str
    status: str  # QUEUED | RUNNING | SUCCEEDED | FAILED | CANCELLED
    created_at: str
    output_dir: str
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    started_at: str | None = None
    finished_at: str | None = None
    cancel_requested: bool = False
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cancel_requested": self.cancel_requested,
            "output_dir": self.output_dir,
            "result": self.result,
            "error": self.error,
        }


def validate_safe_extra_args(raw_args: Any) -> list[str]:
    """Validate HTTP-supplied extra_args against strict flag allowlist."""
    if raw_args is None:
        return []
    if not isinstance(raw_args, list) or not all(isinstance(x, str) for x in raw_args):
        raise ApiBadRequestError("'extra_args' must be a JSON array of strings.")
    if len(raw_args) > 32:
        raise ApiBadRequestError("'extra_args' exceeds maximum length of 32 tokens.")

    validated: list[str] = []
    i = 0
    while i < len(raw_args):
        tok = raw_args[i]
        if tok in SAFE_BOOL_FLAGS:
            validated.append(tok)
            i += 1
            continue
        if tok in SAFE_VALUE_FLAGS:
            if i + 1 >= len(raw_args):
                raise ApiBadRequestError(f"Flag '{tok}' requires a value.")
            val = raw_args[i + 1]
            if not val or val.startswith("-") or len(val) > 64:
                raise ApiBadRequestError(f"Invalid value '{val}' for flag '{tok}'.")
            validated.extend([tok, val])
            i += 2
            continue
        raise ApiBadRequestError(
            f"Disallowed or unknown extra_args token: {tok!r}. "
            f"Allowed flags: {sorted(SAFE_BOOL_FLAGS | SAFE_VALUE_FLAGS)}"
        )
    return validated


class LocalApiService:
    """Application facade coordinating LocalGpuClient for the M2-C HTTP API."""

    def __init__(self, client: LocalGpuClient, config: LocalApiConfig) -> None:
        self._client = client
        self._config = config
        self._allowed_root = config.allowed_root.resolve()
        self._output_root = config.output_root.resolve()
        self._output_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._run_order: list[str] = []

    @property
    def config(self) -> LocalApiConfig:
        return self._config

    def doctor(self, device_index: int | None = None) -> dict[str, Any]:
        idx = self._config.default_device_index if device_index is None else int(device_index)
        return self._client.doctor(device_index=idx).to_dict()

    def status(self, device_index: int | None = None) -> dict[str, Any]:
        idx = self._config.default_device_index if device_index is None else int(device_index)
        return self._client.status(device_index=idx).to_dict()

    def list_workers(self) -> dict[str, Any]:
        manifests = self._client.list_workers()
        workers_out: list[dict[str, Any]] = []
        for m in manifests:
            if self._config.allowed_workers and m.worker_id not in self._config.allowed_workers:
                continue
            venv_installed = True
            try:
                self._client.registry.resolve_venv_python(m.worker_id)
            except WorkerEnvNotInstalledError:
                venv_installed = False
            workers_out.append(
                {
                    "worker_id": m.worker_id,
                    "name": m.name,
                    "version": m.version,
                    "network_policy": m.network_policy.value,
                    "cpu_fallback_supported": m.fallback_policy.cpu_supported,
                    "resources": [r.to_dict() for r in m.resources],
                    "venv_installed": venv_installed,
                }
            )
        return {"schema_version": "1.0", "workers": workers_out}

    def _validate_input_files(self, raw_files: Any) -> dict[str, Any]:
        if not isinstance(raw_files, list) or not raw_files:
            raise ApiBadRequestError("'input_files' must be a non-empty JSON array of file paths.")
        if len(raw_files) > 100:
            raise ApiBadRequestError("'input_files' exceeds maximum of 100 files per run.")

        entries: list[dict[str, str]] = []
        for item in raw_files:
            if not isinstance(item, str) or not item.strip():
                raise ApiBadRequestError("Every entry in 'input_files' must be a non-empty string path.")
            p = Path(item)
            if not p.is_absolute():
                p = self._allowed_root / p
            try:
                resolved = p.resolve(strict=True)
            except OSError as exc:
                raise ApiBadRequestError(f"Input file not found: {item!r}") from exc
            try:
                resolved.relative_to(self._allowed_root)
            except ValueError as exc:
                raise ApiForbiddenError(
                    f"Input file escapes allowed_root: {item!r}",
                    code="PATH_OUTSIDE_ALLOWED_ROOT",
                ) from exc
            if not resolved.is_file():
                raise ApiBadRequestError(f"Input path is not a file: {item!r}")
            entries.append({"path": str(resolved)})
        return {"files": entries}

    def submit_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ApiBadRequestError("Request body must be a JSON object.")

        worker_id = payload.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ApiBadRequestError("'worker_id' is required and must be a non-empty string.")
        worker_id = worker_id.strip()

        if self._config.allowed_workers and worker_id not in self._config.allowed_workers:
            raise ApiForbiddenError(
                f"Worker '{worker_id}' is not in allowed_workers.",
                code="WORKER_NOT_ALLOWED",
            )

        try:
            self._client.registry.load_manifest(worker_id)
        except WorkerManifestInvalidError as exc:
            raise ApiNotFoundError(f"Unknown or invalid worker '{worker_id}': {exc}") from exc

        input_manifest = self._validate_input_files(payload.get("input_files"))
        safe_extra = validate_safe_extra_args(payload.get("extra_args"))
        allow_cpu_fallback = bool(payload.get("allow_cpu_fallback", True))
        allow_eviction = bool(payload.get("allow_eviction", False))
        device_index = int(payload.get("device_index", self._config.default_device_index))

        with self._lock:
            active_count = sum(
                1 for r in self._runs.values() if r.status in ("QUEUED", "RUNNING")
            )
            if active_count >= self._config.max_concurrent_runs:
                raise ApiTooManyRequestsError(
                    f"Concurrent run limit ({self._config.max_concurrent_runs}) reached."
                )

            run_id = f"api_{uuid.uuid4().hex[:12]}"
            job_output_dir = self._output_root / run_id
            record = RunRecord(
                run_id=run_id,
                worker_id=worker_id,
                status="QUEUED",
                created_at=_utc_now_iso(),
                output_dir=str(job_output_dir),
            )
            self._runs[run_id] = record
            self._run_order.append(run_id)
            self._evict_old_completed_locked()

        # Server-owned output-dir and job-id always take precedence
        full_extra_args = [
            *safe_extra,
            "--output-dir",
            str(self._output_root),
            "--job-id",
            run_id,
        ]

        thread = threading.Thread(
            target=self._execute_run_worker,
            name=f"lgpu-api-{run_id}",
            args=(
                record,
                input_manifest,
                full_extra_args,
                device_index,
                allow_eviction,
                allow_cpu_fallback,
            ),
            daemon=True,
        )
        thread.start()
        return record.to_dict()

    def _evict_old_completed_locked(self) -> None:
        while len(self._run_order) > self._config.max_stored_runs:
            oldest_id = self._run_order[0]
            oldest = self._runs.get(oldest_id)
            if oldest is not None and oldest.status in ("QUEUED", "RUNNING"):
                break
            self._run_order.pop(0)
            self._runs.pop(oldest_id, None)

    def _execute_run_worker(
        self,
        record: RunRecord,
        input_manifest: dict[str, Any],
        extra_args: Sequence[str],
        device_index: int,
        allow_eviction: bool,
        allow_cpu_fallback: bool,
    ) -> None:
        with self._lock:
            record.status = "RUNNING"
            record.started_at = _utc_now_iso()

        try:
            result = self._client.run_worker(
                worker_id=record.worker_id,
                extra_args=extra_args,
                input_manifest=input_manifest,
                allowed_root=self._allowed_root,
                device_index=device_index,
                allow_eviction=allow_eviction,
                allow_cpu_fallback=allow_cpu_fallback,
                cancel_event=record.cancel_event,
            )
            res_dict = result.to_dict()
            final_status = result.status
            if final_status not in ("SUCCEEDED", "CANCELLED", "FAILED"):
                final_status = "FAILED"
            with self._lock:
                record.status = final_status
                record.result = res_dict
                record.finished_at = _utc_now_iso()
        except Exception as exc:
            with self._lock:
                record.status = "FAILED"
                record.error = f"{type(exc).__name__}: {exc}"
                record.finished_at = _utc_now_iso()

    def list_runs(self, limit: int = 50) -> dict[str, Any]:
        capped = max(1, min(int(limit), self._config.max_stored_runs))
        with self._lock:
            recent_ids = list(reversed(self._run_order[-capped:]))
            runs = [self._runs[rid].to_dict() for rid in recent_ids if rid in self._runs]
        return {"schema_version": "1.0", "runs": runs}

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise ApiNotFoundError(f"Run '{run_id}' not found.")
            return record.to_dict()

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise ApiNotFoundError(f"Run '{run_id}' not found.")
            record.cancel_requested = True
            record.cancel_event.set()
            return record.to_dict()
