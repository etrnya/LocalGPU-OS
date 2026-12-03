"""Transactional staged output writer for M2-B text_embedding (ZeroRAG-compatible binary Float32)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmbeddingOutputBundle:
    job_dir: Path
    embeddings_bin_path: Path
    records_json_path: Path
    metadata_json_path: Path
    embeddings_bin_sha256: str
    records_json_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_dir": str(self.job_dir),
            "embeddings_bin": str(self.embeddings_bin_path),
            "records_json": str(self.records_json_path),
            "metadata_json": str(self.metadata_json_path),
            "embeddings_bin_sha256": self.embeddings_bin_sha256,
            "records_json_sha256": self.records_json_sha256,
        }


def _write_text_fsync(path: Path, content: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())


def _write_bytes_fsync(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_staged_bundle(
    staging_dir: Path,
    *,
    expected_vector_count: int,
    expected_dimensions: int,
) -> tuple[str, str]:
    bin_file = staging_dir / "embeddings.bin"
    records_file = staging_dir / "records.json"
    meta_file = staging_dir / "metadata.json"

    for required in (bin_file, records_file, meta_file):
        if not required.exists() or not required.is_file():
            raise RuntimeError(f"Staged output missing required file: {required.name}")

    expected_bytes = expected_vector_count * expected_dimensions * 4
    actual_bytes = bin_file.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Staged embeddings.bin byte size mismatch: expected {expected_bytes}, got {actual_bytes}."
        )

    # Verify JSON files are non-empty and cleanly parseable
    records_data = json.loads(records_file.read_text(encoding="utf-8"))
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(records_data, dict) or not isinstance(meta_data, dict):
        raise RuntimeError("Staged JSON outputs must be valid JSON objects.")

    bin_sha = _sha256_file(bin_file)
    rec_sha = _sha256_file(records_file)
    if meta_data.get("embeddings_bin_sha256") != bin_sha:
        raise RuntimeError("Staged metadata.json embeddings_bin_sha256 mismatch.")
    if meta_data.get("records_json_sha256") != rec_sha:
        raise RuntimeError("Staged metadata.json records_json_sha256 mismatch.")

    return bin_sha, rec_sha


def write_embedding_output_atomic(
    *,
    output_root: Path,
    job_id: str,
    vectors: np.ndarray,
    dimensions: int,
    records_payload: dict[str, Any],
    metadata_payload: dict[str, Any],
) -> EmbeddingOutputBundle:
    """Write embeddings.bin, records.json, metadata.json via Windows-safe .staging -> .old -> commit."""
    output_root.mkdir(parents=True, exist_ok=True)
    target_dir = output_root / job_id
    staging_dir = output_root / f".{job_id}.staging.{os.getpid()}"
    old_dir = output_root / f".{job_id}.old.{os.getpid()}"

    # Validate vector matrix strictly before writing
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D vector array, got ndim={vectors.ndim}.")
    if vectors.shape[1] != dimensions:
        raise ValueError(f"Vector dimension mismatch: expected {dimensions}, got {vectors.shape[1]}.")
    f32_le = np.ascontiguousarray(vectors, dtype="<f4")
    if f32_le.size > 0 and not np.isfinite(f32_le).all():
        raise ValueError("Embedding vectors contain NaN or Inf values; refusing to commit.")

    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    if old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)

    staging_dir.mkdir(parents=True, exist_ok=True)
    moved_old = False
    try:
        bin_path = staging_dir / "embeddings.bin"
        records_path = staging_dir / "records.json"
        meta_path = staging_dir / "metadata.json"

        _write_bytes_fsync(bin_path, f32_le.tobytes())
        _write_text_fsync(
            records_path,
            json.dumps(records_payload, indent=2, ensure_ascii=False) + "\n",
        )

        bin_sha = _sha256_file(bin_path)
        rec_sha = _sha256_file(records_path)
        enriched_meta = dict(metadata_payload)
        enriched_meta["embeddings_bin_sha256"] = bin_sha
        enriched_meta["records_json_sha256"] = rec_sha
        enriched_meta["embeddings_bin_size_bytes"] = bin_path.stat().st_size

        _write_text_fsync(
            meta_path,
            json.dumps(enriched_meta, indent=2, ensure_ascii=False) + "\n",
        )

        verified_bin_sha, verified_rec_sha = _verify_staged_bundle(
            staging_dir,
            expected_vector_count=int(f32_le.shape[0]),
            expected_dimensions=dimensions,
        )

        if target_dir.exists():
            os.replace(target_dir, old_dir)
            moved_old = True

        os.replace(staging_dir, target_dir)
    except Exception:
        if moved_old and old_dir.exists() and not target_dir.exists():
            try:
                os.replace(old_dir, target_dir)
            except OSError:
                pass
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    else:
        if moved_old and old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)

    return EmbeddingOutputBundle(
        job_dir=target_dir,
        embeddings_bin_path=target_dir / "embeddings.bin",
        records_json_path=target_dir / "records.json",
        metadata_json_path=target_dir / "metadata.json",
        embeddings_bin_sha256=verified_bin_sha,
        records_json_sha256=verified_rec_sha,
    )
