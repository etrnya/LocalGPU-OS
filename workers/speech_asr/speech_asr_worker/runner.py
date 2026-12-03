"""LocalGPU-OS M3-C Offline Speech ASR Worker (`speech_asr`).

Strict invariants:
- RUNTIME_OFFLINE: faster-whisper enforces `local_files_only=True`.
- Audio/video decoded via local ffmpeg to 16kHz mono PCM WAV (bypasses PyAV).
- Windows CUDA DLL auto-registration via os.add_dll_directory().
- Cooperative 7-step cancellation between files and between segments.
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
import wave

from localgpu_os.sdk import WorkerContext

WORKER_VERSION = "1.0.0"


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


def _register_windows_cuda_dlls() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    for site_dir in sys.path:
        nvidia_root = Path(site_dir) / "nvidia"
        if nvidia_root.is_dir():
            for bin_dir in nvidia_root.glob("*/bin"):
                if bin_dir.is_dir():
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except OSError:
                        pass


def _decode_to_16k_mono_wav(ffmpeg_bin: str, src_path: Path, dst_wav: Path) -> float:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=300.0,
        check=False,
    )
    if proc.returncode != 0 or not dst_wav.exists():
        raise RuntimeError(f"ffmpeg decode failed for {src_path.name}: {proc.stderr.strip()}")
    with wave.open(str(dst_wav), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 16000
        return round(frames / float(rate), 3)


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(segments: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_ts = format_srt_timestamp(float(seg["start"]))
        end_ts = format_srt_timestamp(float(seg["end"]))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{seg['text'].strip()}\n")
    return "\n".join(blocks)


def render_markdown(
    job_id: str,
    model_size: str,
    language: str,
    cuda_verified: bool,
    file_results: list[dict[str, Any]],
) -> str:
    lines = [
        "---",
        f"job_id: {job_id}",
        f"worker: speech_asr",
        f"model: {model_size}",
        f"language: {language}",
        f"cuda_verified: {str(cuda_verified).lower()}",
        "---",
        "",
        f"# Speech ASR Transcript ({job_id})",
        "",
    ]
    for item in file_results:
        lines.append(f"## {item['source_file']} ({item['duration_seconds']}s)")
        lines.append("")
        for seg in item["segments"]:
            lines.append(f"- **[{format_srt_timestamp(seg['start'])}]** {seg['text'].strip()}")
        lines.append("")
    return "\n".join(lines)


def _transcribe_mock(
    wav_path: Path,
    duration_s: float,
    language: str,
    ctx: WorkerContext,
    delay_s: float = 0.0,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Deterministic offline mock engine for CI/contract tests without GB-sized weights."""
    seg_count = max(1, int(round(duration_s)))
    step = duration_s / float(seg_count) if duration_s > 0 else 1.0
    segments: list[dict[str, Any]] = []
    for i in range(seg_count):
        if ctx.check_cancelled() is not None:
            raise InterruptedError("cancelled")
        if delay_s > 0:
            time.sleep(delay_s)
        segments.append(
            {
                "id": i + 1,
                "start": round(i * step, 3),
                "end": round((i + 1) * step, 3),
                "text": f"[mock-asr] segment {i + 1} from {wav_path.stem}",
            }
        )
    return segments, language or "zh", False


def _transcribe_faster_whisper(
    wav_path: Path,
    model_size: str,
    model_dir: str | None,
    language: str | None,
    compute_backend: str,
    ctx: WorkerContext,
) -> tuple[list[dict[str, Any]], str, bool]:
    _register_windows_cuda_dlls()
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed in workers/speech_asr/.venv. "
            "Install requirements.txt or use --backend mock for offline testing."
        ) from exc

    use_cuda = compute_backend == "cuda"
    device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"
    model_ref = model_dir if model_dir else model_size
    model = WhisperModel(
        model_ref,
        device=device,
        compute_type=compute_type,
        local_files_only=True,
    )
    seg_iter, info = model.transcribe(
        str(wav_path),
        language=language if language and language != "auto" else None,
        vad_filter=True,
    )
    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(seg_iter, start=1):
        if ctx.check_cancelled() is not None:
            raise InterruptedError("cancelled")
        segments.append(
            {
                "id": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": str(seg.text).strip(),
            }
        )
    detected_lang = getattr(info, "language", None) or (language or "unknown")
    return segments, str(detected_lang), use_cuda


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="speech_asr_worker")
    parser.add_argument("--output-dir", required=True, help="Target output directory")
    parser.add_argument("--job-id", default="asr_job", help="Job identifier")
    parser.add_argument("--backend", choices=("faster_whisper", "mock"), default="faster_whisper")
    parser.add_argument("--model-size", default="large-v3-turbo")
    parser.add_argument("--model-dir", default=None, help="Optional local CTranslate2 model directory")
    parser.add_argument("--language", default="auto", help="ISO language code or 'auto'")
    parser.add_argument("--mock-delay", type=float, default=0.0, help="Per-segment delay for cancel testing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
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

    t_start = time.monotonic()
    target_dir = Path(args.output_dir).resolve()
    staging_dir = target_dir.parent / f".{target_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    file_results: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []
    last_lang = args.language
    cuda_verified = False
    total_audio_s = 0.0

    try:
        for idx, entry in enumerate(files, start=1):
            if ctx.check_cancelled() is not None:
                raise InterruptedError("cancelled")

            src_path = Path(entry["path"] if isinstance(entry, dict) else str(entry))
            pcm_wav = ctx.temp_dir / f"decoded_{idx:03d}_{src_path.stem}.wav"
            duration_s = _decode_to_16k_mono_wav(ffmpeg_bin, src_path, pcm_wav)
            total_audio_s += duration_s

            item_t0 = time.monotonic()
            if args.backend == "mock":
                segs, lang, is_cuda = _transcribe_mock(
                    wav_path=pcm_wav,
                    duration_s=duration_s,
                    language=args.language if args.language != "auto" else "zh",
                    ctx=ctx,
                    delay_s=args.mock_delay,
                )
            else:
                segs, lang, is_cuda = _transcribe_faster_whisper(
                    wav_path=pcm_wav,
                    model_size=args.model_size,
                    model_dir=args.model_dir,
                    language=args.language,
                    compute_backend=ctx.compute_backend,
                    ctx=ctx,
                )
            elapsed_s = max(0.001, time.monotonic() - item_t0)
            rtf = round(elapsed_s / duration_s, 4) if duration_s > 0 else 0.0
            last_lang = lang
            cuda_verified = cuda_verified or is_cuda

            file_results.append(
                {
                    "source_file": src_path.name,
                    "duration_seconds": duration_s,
                    "language": lang,
                    "elapsed_seconds": round(elapsed_s, 3),
                    "rtf": rtf,
                    "segments": segs,
                }
            )
            all_segments.extend(segs)

        if ctx.check_cancelled() is not None:
            raise InterruptedError("cancelled")

        total_elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)

        json_path = staging_dir / "transcript.json"
        with json_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "job_id": args.job_id,
                    "backend": args.backend,
                    "model_size": args.model_size,
                    "language": last_lang,
                    "cuda_verified": cuda_verified,
                    "total_audio_seconds": round(total_audio_s, 3),
                    "files": file_results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        srt_path = staging_dir / "transcript.srt"
        with srt_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(render_srt(all_segments))
            f.flush()
            os.fsync(f.fileno())

        md_path = staging_dir / "transcript.md"
        with md_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(render_markdown(args.job_id, args.model_size, last_lang, cuda_verified, file_results))
            f.flush()
            os.fsync(f.fileno())

        meta_path = staging_dir / "metadata.json"
        with meta_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "schema_version": "1.0",
                    "worker_id": "speech_asr",
                    "worker_version": WORKER_VERSION,
                    "job_id": args.job_id,
                    "completed_at": _utc_now_iso(),
                    "backend": args.backend,
                    "model_size": args.model_size,
                    "compute_backend": ctx.compute_backend,
                    "cuda_verified": cuda_verified,
                    "network_policy": ctx.network_policy,
                    "total_audio_seconds": round(total_audio_s, 3),
                    "total_segments": len(all_segments),
                    "elapsed_ms": total_elapsed_ms,
                    "artifacts": {
                        "transcript_json": {"filename": "transcript.json", "sha256": _sha256_file(json_path)},
                        "transcript_srt": {"filename": "transcript.srt", "sha256": _sha256_file(srt_path)},
                        "transcript_md": {"filename": "transcript.md", "sha256": _sha256_file(md_path)},
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        _commit_directory_atomic(staging_dir, target_dir)
    except InterruptedError:
        shutil.rmtree(staging_dir, ignore_errors=True)
        ctx.cleanup_temp_dir()
        ctx.release_lease()
        ctx.write_cancelled(details={"job_id": args.job_id, "processed_files": len(file_results)})
        return 130
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        ctx.cleanup_temp_dir()

    ctx.write_result(
        {
            "status": "SUCCEEDED",
            "job_id": args.job_id,
            "output_dir": str(target_dir),
            "backend": args.backend,
            "model_size": args.model_size,
            "cuda_verified": cuda_verified,
            "total_audio_seconds": round(total_audio_s, 3),
            "total_segments": len(all_segments),
            "elapsed_ms": total_elapsed_ms,
        }
    )
    return 0
