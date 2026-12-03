"""LocalGPU-OS M3-A Offline Local LLM Worker (Loopback Ollama / OpenAI-Compat).

Strict invariants:
- Pure Python 3.10+ standard library (zero heavy AI dependencies).
- RUNTIME_OFFLINE: strict loopback HTTP allowlist (127.0.0.1 / localhost / [::1]).
- Windows-safe atomic directory replacement (.staging -> .old -> commit).
- Cooperative 7-step cancellation between every prompt item.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from localgpu_os.sdk import WorkerContext

WORKER_VERSION = "1.0.0"
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SUPPORTED_BACKENDS = ("ollama", "openai_compat")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_loopback_endpoint(endpoint: str) -> str:
    """Enforce strict loopback-only HTTP URL allowlist (SSRF prevention)."""
    raw = (endpoint or "").strip().rstrip("/")
    parsed = urllib_parse.urlparse(raw)
    if parsed.scheme != "http":
        raise ValueError(
            f"Disallowed endpoint scheme '{parsed.scheme}': only loopback 'http://' is permitted."
        )
    hostname = (parsed.hostname or "").lower()
    if hostname not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Disallowed non-loopback endpoint host '{hostname}': "
            f"only {sorted(_ALLOWED_LOOPBACK_HOSTS)} are permitted under RUNTIME_OFFLINE."
        )
    if parsed.username or parsed.password:
        raise ValueError("Endpoint URL must not embed credentials.")
    return raw


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _commit_directory_atomic(staging_dir: Path, target_dir: Path) -> None:
    """Windows-safe atomic directory replacement (.staging -> .old -> commit)."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = target_dir.parent / f".{target_dir.name}.old.{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)

    had_existing = target_dir.exists()
    if had_existing:
        os.replace(target_dir, backup_dir)

    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if had_existing and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    else:
        if had_existing and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _load_prompt_items(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    files = manifest.get("files") or []
    if not isinstance(files, list) or not files:
        raise ValueError("Input manifest must contain a non-empty 'files' list.")

    items: list[dict[str, Any]] = []
    idx = 0
    for entry in files:
        path = Path(entry["path"] if isinstance(entry, dict) else str(entry))
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        suffix = path.suffix.lower()
        text = path.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_no} must be a JSON object.")
                idx += 1
                items.append(
                    {
                        "id": str(obj.get("id") or f"item_{idx:04d}"),
                        "source_file": path.name,
                        "prompt": str(obj.get("prompt") or ""),
                        "system": str(obj.get("system") or ""),
                        "format": obj.get("format"),
                    }
                )
        elif suffix == ".json":
            data = json.loads(text)
            raw_list = data.get("items") if isinstance(data, dict) else data
            if not isinstance(raw_list, list):
                raise ValueError(f"{path} must be a JSON array or object with 'items' array.")
            for obj in raw_list:
                if not isinstance(obj, dict):
                    raise ValueError(f"{path} items must be JSON objects.")
                idx += 1
                items.append(
                    {
                        "id": str(obj.get("id") or f"item_{idx:04d}"),
                        "source_file": path.name,
                        "prompt": str(obj.get("prompt") or ""),
                        "system": str(obj.get("system") or ""),
                        "format": obj.get("format"),
                    }
                )
        else:
            idx += 1
            items.append(
                {
                    "id": path.stem,
                    "source_file": path.name,
                    "prompt": text,
                    "system": "",
                    "format": None,
                }
            )
    return items


def _post_json_loopback(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib_request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    # Bypass system proxies strictly for local loopback IPC
    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _invoke_ollama(
    endpoint: str,
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    max_tokens: int,
    keep_alive: str,
    want_json: bool,
    timeout_s: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if system:
        payload["system"] = system
    if want_json:
        payload["format"] = "json"

    data = _post_json_loopback(f"{endpoint}/api/generate", payload, timeout_s)
    return {
        "response_text": str(data.get("response") or ""),
        "prompt_tokens": int(data.get("prompt_eval_count") or 0),
        "completion_tokens": int(data.get("eval_count") or 0),
    }


def _invoke_openai_compat(
    endpoint: str,
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    max_tokens: int,
    want_json: bool,
    timeout_s: float,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if want_json:
        payload["response_format"] = {"type": "json_object"}

    data = _post_json_loopback(f"{endpoint}/v1/chat/completions", payload, timeout_s)
    choices = data.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    return {
        "response_text": content,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local_llm_worker")
    parser.add_argument("--output-dir", required=True, help="Target output directory")
    parser.add_argument("--job-id", default="local_llm_job", help="Job identifier")
    parser.add_argument("--backend", choices=_SUPPORTED_BACKENDS, default="ollama")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--keep-alive", default="0")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--format-json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
    if not (0.0 <= args.temperature <= 2.0):
        print("Error: --temperature must be between 0.0 and 2.0.", file=sys.stderr)
        return 2
    if not (1 <= args.max_tokens <= 32768):
        print("Error: --max-tokens must be between 1 and 32768.", file=sys.stderr)
        return 2

    try:
        endpoint = validate_loopback_endpoint(args.endpoint)
    except ValueError as exc:
        print(f"Security error: {exc}", file=sys.stderr)
        return 2

    ctx = WorkerContext.from_env()
    manifest = ctx.load_input_manifest()
    if manifest is None:
        print("Error: LOCALGPU_INPUT_MANIFEST is required.", file=sys.stderr)
        return 2

    items = _load_prompt_items(manifest)
    t_start = time.monotonic()

    records: list[dict[str, Any]] = []
    succeeded = 0
    skipped_empty = 0
    failed = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for item in items:
        if ctx.check_cancelled() is not None:
            ctx.cleanup_temp_dir()
            ctx.release_lease()
            ctx.write_cancelled(
                details={
                    "job_id": args.job_id,
                    "processed_items": len(records),
                    "total_items": len(items),
                }
            )
            return 130

        prompt_text = item["prompt"].strip()
        if not prompt_text:
            skipped_empty += 1
            records.append(
                {
                    "id": item["id"],
                    "source_file": item["source_file"],
                    "status": "SKIPPED_EMPTY",
                    "response_text": "",
                    "parsed_json": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "elapsed_ms": 0.0,
                    "error": None,
                }
            )
            continue

        want_json = bool(args.format_json or item.get("format") == "json")
        item_t0 = time.monotonic()
        try:
            if args.backend == "ollama":
                res = _invoke_ollama(
                    endpoint=endpoint,
                    model=args.model,
                    prompt=prompt_text,
                    system=item["system"],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    keep_alive=args.keep_alive,
                    want_json=want_json,
                    timeout_s=args.request_timeout,
                )
            else:
                res = _invoke_openai_compat(
                    endpoint=endpoint,
                    model=args.model,
                    prompt=prompt_text,
                    system=item["system"],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    want_json=want_json,
                    timeout_s=args.request_timeout,
                )

            parsed_json: Any = None
            parse_err: str | None = None
            if want_json:
                try:
                    parsed_json = json.loads(res["response_text"])
                except json.JSONDecodeError as je:
                    parse_err = f"Invalid JSON response: {je}"

            elapsed_ms = round((time.monotonic() - item_t0) * 1000.0, 2)
            total_prompt_tokens += res["prompt_tokens"]
            total_completion_tokens += res["completion_tokens"]

            if parse_err is not None:
                failed += 1
                records.append(
                    {
                        "id": item["id"],
                        "source_file": item["source_file"],
                        "status": "FAILED",
                        "response_text": res["response_text"],
                        "parsed_json": None,
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "elapsed_ms": elapsed_ms,
                        "error": parse_err,
                    }
                )
            else:
                succeeded += 1
                records.append(
                    {
                        "id": item["id"],
                        "source_file": item["source_file"],
                        "status": "SUCCEEDED",
                        "response_text": res["response_text"],
                        "parsed_json": parsed_json,
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "elapsed_ms": elapsed_ms,
                        "error": None,
                    }
                )
        except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            failed += 1
            records.append(
                {
                    "id": item["id"],
                    "source_file": item["source_file"],
                    "status": "FAILED",
                    "response_text": "",
                    "parsed_json": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "elapsed_ms": round((time.monotonic() - item_t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )

    # Final cancellation check before committing atomic output
    if ctx.check_cancelled() is not None:
        ctx.cleanup_temp_dir()
        ctx.release_lease()
        ctx.write_cancelled(
            details={"job_id": args.job_id, "processed_items": len(records), "total_items": len(items)}
        )
        return 130

    total_elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)
    target_dir = Path(args.output_dir).resolve()
    staging_dir = target_dir.parent / f".{target_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        results_path = staging_dir / "results.jsonl"
        with results_path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        summary_payload = {
            "job_id": args.job_id,
            "total_items": len(items),
            "succeeded": succeeded,
            "skipped_empty": skipped_empty,
            "failed": failed,
            "cancelled": False,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "elapsed_ms": total_elapsed_ms,
        }
        summary_path = staging_dir / "summary.json"
        with summary_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())

        metadata_payload = {
            "schema_version": "1.0",
            "worker_id": "local_llm",
            "worker_version": WORKER_VERSION,
            "job_id": args.job_id,
            "completed_at": _utc_now_iso(),
            "backend": args.backend,
            "endpoint": endpoint,
            "model": args.model,
            "compute_backend": ctx.compute_backend,
            "network_policy": ctx.network_policy,
            "artifacts": {
                "results_jsonl": {
                    "filename": "results.jsonl",
                    "sha256": _sha256_file(results_path),
                },
                "summary_json": {
                    "filename": "summary.json",
                    "sha256": _sha256_file(summary_path),
                },
            },
        }
        metadata_path = staging_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(metadata_payload, ensure_ascii=False, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())

        _commit_directory_atomic(staging_dir, target_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    ctx.write_result(
        {
            "status": "SUCCEEDED" if failed == 0 else "PARTIAL_FAILURE",
            "job_id": args.job_id,
            "output_dir": str(target_dir),
            "backend": args.backend,
            "model": args.model,
            "total_items": len(items),
            "succeeded": succeeded,
            "skipped_empty": skipped_empty,
            "failed": failed,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "elapsed_ms": total_elapsed_ms,
        }
    )
    return 0 if failed == 0 else 1
