"""LocalGPU-OS M3-B NVENC Hardware Video Encode Worker (`video_nvenc`).

Strict invariants:
- Pure Python 3.10+ standard library + local ffmpeg binary (shell=False).
- Probes available FFmpeg encoders and honestly reports `nvenc_verified`.
- Cooperative 7-step cancellation: terminates child ffmpeg immediately on cancel.
- Windows-safe atomic directory replacement (.staging -> .old -> commit).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

from localgpu_os.sdk import WorkerContext

WORKER_VERSION = "1.0.0"

_NVENC_CODEC_MAP = {
    "h264": "h264_nvenc",
    "hevc": "hevc_nvenc",
    "av1": "av1_nvenc",
}
_CPU_CODEC_MAP = {
    "h264": "libx264",
    "hevc": "libx265",
    "av1": "libsvtav1",
}
_VALID_NVENC_PRESETS = frozenset({"p1", "p2", "p3", "p4", "p5", "p6", "p7"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def probe_ffmpeg_encoders(ffmpeg_bin: str) -> set[str]:
    """Query local ffmpeg for compiled/available video encoder names."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=15.0,
        check=False,
    )
    encoders: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            encoders.add(parts[1])
    return encoders


def build_ffmpeg_command(
    ffmpeg_bin: str,
    input_path: Path,
    output_path: Path,
    encoder: str,
    preset: str,
    cq: int,
    use_nvenc: bool,
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-c:v",
        encoder,
    ]
    if use_nvenc:
        cmd.extend(["-preset", preset, "-rc", "vbr", "-cq", str(cq)])
    else:
        cmd.extend(["-preset", "medium", "-crf", str(cq)])
    cmd.extend(["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(output_path)])
    return cmd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video_nvenc_worker")
    parser.add_argument("--output-dir", required=True, help="Target output directory")
    parser.add_argument("--job-id", default="nvenc_job", help="Job identifier")
    parser.add_argument("--codec", choices=("h264", "hevc", "av1"), default="h264")
    parser.add_argument("--preset", default="p4", help="NVENC preset (p1-p7)")
    parser.add_argument("--cq", type=int, default=24, help="Constant quality (0-51)")
    parser.add_argument("--strict-backend", action="store_true", help="Fail if NVENC unavailable on CUDA")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
    if args.preset not in _VALID_NVENC_PRESETS:
        print(f"Error: --preset must be one of {sorted(_VALID_NVENC_PRESETS)}.", file=sys.stderr)
        return 2
    if not (0 <= args.cq <= 51):
        print("Error: --cq must be between 0 and 51.", file=sys.stderr)
        return 2

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Error: ffmpeg executable not found on PATH.", file=sys.stderr)
        return 2

    ctx = WorkerContext.from_env()
    manifest = ctx.load_input_manifest()
    if manifest is None:
        print("Error: LOCALGPU_INPUT_MANIFEST is required.", file=sys.stderr)
        return 2
    files = manifest.get("files") or []
    if not isinstance(files, list) or not files:
        print("Error: Input manifest must contain a non-empty 'files' list.", file=sys.stderr)
        return 2

    available_encoders = probe_ffmpeg_encoders(ffmpeg_bin)
    want_nvenc = ctx.compute_backend == "cuda"
    nvenc_encoder = _NVENC_CODEC_MAP[args.codec]
    cpu_encoder = _CPU_CODEC_MAP[args.codec]

    if want_nvenc and nvenc_encoder in available_encoders:
        encoder = nvenc_encoder
        use_nvenc = True
    else:
        if want_nvenc and args.strict_backend:
            print(f"Error: NVENC encoder '{nvenc_encoder}' is not available in local ffmpeg.", file=sys.stderr)
            return 2
        if cpu_encoder not in available_encoders:
            print(f"Error: Fallback CPU encoder '{cpu_encoder}' is not available in local ffmpeg.", file=sys.stderr)
            return 2
        encoder = cpu_encoder
        use_nvenc = False

    t_start = time.monotonic()
    target_dir = Path(args.output_dir).resolve()
    staging_dir = target_dir.parent / f".{target_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0

    try:
        for idx, entry in enumerate(files, start=1):
            if ctx.check_cancelled() is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)
                ctx.cleanup_temp_dir()
                ctx.release_lease()
                ctx.write_cancelled(details={"job_id": args.job_id, "processed_files": len(records)})
                return 130

            in_path = Path(entry["path"] if isinstance(entry, dict) else str(entry))
            out_name = f"{in_path.stem}_{args.codec}_{idx:02d}.mp4"
            out_path = staging_dir / out_name
            cmd = build_ffmpeg_command(
                ffmpeg_bin=ffmpeg_bin,
                input_path=in_path,
                output_path=out_path,
                encoder=encoder,
                preset=args.preset,
                cq=args.cq,
                use_nvenc=use_nvenc,
            )

            item_t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
            )

            cancelled_mid_encode = False
            while proc.poll() is None:
                if ctx.check_cancelled() is not None:
                    cancelled_mid_encode = True
                    try:
                        proc.terminate()
                        proc.wait(timeout=3.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                    break
                time.sleep(min(0.15, ctx.poll_interval_seconds))

            if cancelled_mid_encode:
                shutil.rmtree(staging_dir, ignore_errors=True)
                ctx.cleanup_temp_dir()
                ctx.release_lease()
                ctx.write_cancelled(details={"job_id": args.job_id, "processed_files": len(records)})
                return 130

            _, stderr_text = proc.communicate()
            elapsed_ms = round((time.monotonic() - item_t0) * 1000.0, 2)
            in_bytes = in_path.stat().st_size if in_path.exists() else 0

            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                out_bytes = out_path.stat().st_size
                ratio = round(out_bytes / in_bytes, 4) if in_bytes > 0 else None
                succeeded += 1
                records.append(
                    {
                        "source_file": in_path.name,
                        "output_file": out_name,
                        "status": "SUCCEEDED",
                        "encoder_used": encoder,
                        "nvenc_verified": use_nvenc,
                        "input_bytes": in_bytes,
                        "output_bytes": out_bytes,
                        "compression_ratio": ratio,
                        "sha256": _sha256_file(out_path),
                        "elapsed_ms": elapsed_ms,
                        "error": None,
                    }
                )
            else:
                failed += 1
                records.append(
                    {
                        "source_file": in_path.name,
                        "output_file": None,
                        "status": "FAILED",
                        "encoder_used": encoder,
                        "nvenc_verified": use_nvenc,
                        "input_bytes": in_bytes,
                        "output_bytes": 0,
                        "compression_ratio": None,
                        "sha256": None,
                        "elapsed_ms": elapsed_ms,
                        "error": stderr_text.strip()[:500] or f"ffmpeg exit code {proc.returncode}",
                    }
                )

        if ctx.check_cancelled() is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
            ctx.cleanup_temp_dir()
            ctx.release_lease()
            ctx.write_cancelled(details={"job_id": args.job_id, "processed_files": len(records)})
            return 130

        total_elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)
        manifest_path = staging_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump({"job_id": args.job_id, "items": records}, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        metadata_path = staging_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "schema_version": "1.0",
                    "worker_id": "video_nvenc",
                    "worker_version": WORKER_VERSION,
                    "job_id": args.job_id,
                    "completed_at": _utc_now_iso(),
                    "codec": args.codec,
                    "encoder_used": encoder,
                    "nvenc_verified": use_nvenc,
                    "compute_backend": ctx.compute_backend,
                    "network_policy": ctx.network_policy,
                    "succeeded": succeeded,
                    "failed": failed,
                    "elapsed_ms": total_elapsed_ms,
                    "manifest_sha256": _sha256_file(manifest_path),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
            f.write("\n")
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
            "codec": args.codec,
            "encoder_used": encoder,
            "nvenc_verified": use_nvenc,
            "succeeded": succeeded,
            "failed": failed,
            "elapsed_ms": total_elapsed_ms,
        }
    )
    return 0 if failed == 0 else 1
