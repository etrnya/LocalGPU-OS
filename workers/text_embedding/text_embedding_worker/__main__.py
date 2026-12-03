"""CLI & LocalGPU-OS WorkerRuntime entrypoint for `text_embedding` (M2-B)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Any, Sequence

from text_embedding_worker import __version__
from text_embedding_worker.embedding_engine import (
    EmbeddingCancelledError,
    OnnxEmbeddingEngine,
)
from text_embedding_worker.input_loader import EmbeddingInputError, load_text_records
from text_embedding_worker.output_writer import write_embedding_output_atomic


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _classify_error_kind(exc: BaseException) -> str:
    if isinstance(exc, MemoryError):
        return "OOM"
    msg = str(exc).lower()
    if any(
        token in msg
        for token in (
            "out of memory",
            "cuda out of memory",
            "cudamalloc",
            "bfc_arena",
            "failed to allocate memory",
            "std::bad_alloc",
        )
    ):
        return "OOM"
    if isinstance(exc, EmbeddingInputError):
        return "INPUT_ERROR"
    return "RUNTIME_ERROR"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text_embedding_worker",
        description="LocalGPU-OS Offline Text Embedding Worker (ONNX / BGE-M3)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root output directory for job bundles (default: <LOCALGPU_WORK_DIR>/output)",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Optional base job ID prefix (default: LOCALGPU_RUN_ID)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Offline ONNX model directory containing model.onnx, tokenizer.json, model_checksums.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for ONNX embedding inference (default: 16)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence token length (default: 512, max: 8192)",
    )
    parser.add_argument(
        "--split-paragraphs",
        action="store_true",
        help="Split .txt/.md inputs into paragraph records separated by blank lines",
    )
    parser.add_argument(
        "--strict-backend",
        action="store_true",
        help="Fail instead of falling back to CPU if requested CUDA provider is unavailable",
    )
    return parser


def _handle_cancel(ctx: Any, reason: str) -> int:
    ctx.cleanup_temp_dir()
    released = ctx.release_lease()
    ctx.write_cancelled({"reason": reason, "released_by_worker": released})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from localgpu_os.sdk import WorkerContext

    parser = _build_parser()
    args = parser.parse_args(argv)
    ctx = WorkerContext.from_env()

    output_root = args.output_dir if args.output_dir is not None else (ctx.work_dir / "output")
    base_job_id = args.job_id or ctx.run_id
    max_cpu_threads = int(os.environ.get("LOCALGPU_MAX_CPU_THREADS", "4"))

    manifest = ctx.load_input_manifest()
    if not manifest or not manifest.get("files"):
        ctx.write_result(
            {
                "status": "FAILED",
                "error": "No input files provided in LOCALGPU_INPUT_MANIFEST.",
                "worker_version": __version__,
            }
        )
        return 1

    files = manifest["files"]
    jobs_summary: list[dict[str, Any]] = []
    any_failed = False
    engine: OnnxEmbeddingEngine | None = None

    for idx, entry in enumerate(files, start=1):
        sig = ctx.check_cancelled()
        if sig is not None:
            return _handle_cancel(ctx, sig.reason)

        source_path = Path(entry["path"])
        job_id = base_job_id if len(files) == 1 else f"{base_job_id}_{idx:03d}"
        t0 = time.monotonic()

        try:
            records = load_text_records(
                source_path,
                split_paragraphs=args.split_paragraphs,
            )

            # Lazy-init ONNX engine once per worker invocation
            if engine is None:
                engine = OnnxEmbeddingEngine(
                    model_dir=args.model_dir,
                    requested_backend=ctx.compute_backend,
                    intra_op_num_threads=max_cpu_threads,
                    strict_backend=args.strict_backend,
                    max_length=args.max_length,
                )

            non_empty_indices = [i for i, r in enumerate(records) if not r.is_empty]
            non_empty_texts = [records[i].text for i in non_empty_indices]

            batch_result = engine.embed_texts(
                non_empty_texts,
                batch_size=args.batch_size,
                cancel_check=lambda: ctx.check_cancelled() is not None,
            )
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

            # Build per-record alignment table
            vector_idx_by_rec: dict[int, tuple[int, int]] = {}
            for vec_idx, (rec_idx, tok_cnt) in enumerate(
                zip(non_empty_indices, batch_result.token_counts)
            ):
                vector_idx_by_rec[rec_idx] = (vec_idx, tok_cnt)

            records_out: list[dict[str, Any]] = []
            for rec_idx, rec in enumerate(records):
                if rec_idx in vector_idx_by_rec:
                    vec_idx, tok_cnt = vector_idx_by_rec[rec_idx]
                    records_out.append(
                        {
                            "record_id": rec.record_id,
                            "vector_index": vec_idx,
                            "status": "EMBEDDED",
                            "char_count": rec.char_count,
                            "token_count": tok_cnt,
                            "text_sha256": rec.text_sha256,
                            "metadata": rec.metadata,
                        }
                    )
                else:
                    records_out.append(
                        {
                            "record_id": rec.record_id,
                            "vector_index": None,
                            "status": "SKIPPED_EMPTY",
                            "char_count": 0,
                            "token_count": 0,
                            "text_sha256": rec.text_sha256,
                            "metadata": rec.metadata,
                        }
                    )

            valid_count = len(non_empty_indices)
            skipped_count = len(records) - valid_count
            throughput = round(valid_count / (elapsed_ms / 1000.0), 2) if elapsed_ms > 0 else 0.0

            records_payload: dict[str, Any] = {
                "schema_version": "1.0",
                "source_file": source_path.name,
                "model_id": engine.model_id,
                "dimensions": engine.dimensions,
                "total_records": len(records),
                "valid_vector_count": valid_count,
                "skipped_empty_count": skipped_count,
                "records": records_out,
            }

            metadata_payload: dict[str, Any] = {
                "schema_version": "1.0",
                "job_id": job_id,
                "run_id": ctx.run_id,
                "worker_id": ctx.worker_id,
                "worker_version": __version__,
                "source_file": source_path.name,
                "source_size_bytes": source_path.stat().st_size,
                "model_id": engine.model_id,
                "dimensions": engine.dimensions,
                "dtype": "float32",
                "endianness": "little",
                "normalized": True,
                "pooling": engine.pooling,
                "batch_size": args.batch_size,
                "max_length": engine.max_length,
                "total_records": len(records),
                "valid_vector_count": valid_count,
                "skipped_empty_count": skipped_count,
                "compute_backend": engine.audit.actual_backend,
                "cuda_verified": engine.audit.cuda_verified,
                "network_policy": ctx.network_policy,
                "backend_audit": engine.audit.to_dict(),
                "processing_time_ms": elapsed_ms,
                "throughput_texts_per_sec": throughput,
                "processed_at": _utc_now_iso(),
            }

            bundle = write_embedding_output_atomic(
                output_root=output_root,
                job_id=job_id,
                vectors=batch_result.vectors,
                dimensions=engine.dimensions,
                records_payload=records_payload,
                metadata_payload=metadata_payload,
            )

            jobs_summary.append(
                {
                    "job_id": job_id,
                    "source_file": source_path.name,
                    "status": "SUCCEEDED",
                    "model_id": engine.model_id,
                    "dimensions": engine.dimensions,
                    "valid_vector_count": valid_count,
                    "skipped_empty_count": skipped_count,
                    "actual_backend": engine.audit.actual_backend,
                    "cuda_verified": engine.audit.cuda_verified,
                    "processing_time_ms": elapsed_ms,
                    "throughput_texts_per_sec": throughput,
                    "outputs": bundle.to_dict(),
                }
            )
        except EmbeddingCancelledError as exc:
            return _handle_cancel(ctx, str(exc))
        except Exception as exc:
            any_failed = True
            jobs_summary.append(
                {
                    "job_id": job_id,
                    "source_file": source_path.name,
                    "status": "FAILED",
                    "error_kind": _classify_error_kind(exc),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    ctx.write_result(
        {
            "status": "PARTIAL_OR_FAILED" if any_failed else "SUCCEEDED",
            "worker_id": ctx.worker_id,
            "worker_version": __version__,
            "run_id": ctx.run_id,
            "compute_backend": engine.audit.actual_backend if engine is not None else ctx.compute_backend,
            "cuda_verified": engine.audit.cuda_verified if engine is not None else False,
            "total_files": len(files),
            "succeeded_files": sum(1 for j in jobs_summary if j["status"] == "SUCCEEDED"),
            "failed_files": sum(1 for j in jobs_summary if j["status"] != "SUCCEEDED"),
            "jobs": jobs_summary,
        }
    )
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
