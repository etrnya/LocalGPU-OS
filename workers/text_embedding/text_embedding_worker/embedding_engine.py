"""Offline ONNX Runtime GPU/CPU text embedding engine with SHA-256 audit and CUDA verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class ModelIntegrityError(RuntimeError):
    """Raised when offline model files or checksums fail pre-load SHA-256 verification."""


class EmbeddingCancelledError(RuntimeError):
    """Raised when a cooperative cancellation signal is observed between batches."""


@dataclass(frozen=True)
class EmbeddingBackendAudit:
    requested_backend: str
    actual_backend: str
    cuda_verified: bool
    available_providers: tuple[str, ...]
    active_providers: tuple[str, ...]
    model_id: str
    dimensions: int
    pooling: str
    model_manifest: tuple[dict[str, Any], ...]
    checksums_verified: bool
    onnxruntime_version: str
    intra_op_num_threads: int
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "cuda_verified": self.cuda_verified,
            "available_providers": list(self.available_providers),
            "active_providers": list(self.active_providers),
            "model_id": self.model_id,
            "dimensions": self.dimensions,
            "pooling": self.pooling,
            "model_manifest": list(self.model_manifest),
            "checksums_verified": self.checksums_verified,
            "onnxruntime_version": self.onnxruntime_version,
            "intra_op_num_threads": self.intra_op_num_threads,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class EmbeddingBatchResult:
    vectors: np.ndarray  # shape (N, dimensions), dtype <f4, L2-normalized
    token_counts: tuple[int, ...]


def _sha256_file_streaming(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 without loading multi-GB ONNX external weight files into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


def default_model_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models" / "bge-m3"


def verify_model_directory(
    model_dir: Path,
    checksums_path: Path | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Verify all declared model & tokenizer files against model_checksums.json (Fail-Closed)."""
    resolved_dir = model_dir.resolve()
    cs_path = (checksums_path or (resolved_dir / "model_checksums.json")).resolve()
    if not cs_path.exists() or not cs_path.is_file():
        raise ModelIntegrityError(f"Missing model_checksums.json: {cs_path}")

    try:
        meta = json.loads(cs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelIntegrityError(f"Invalid model_checksums.json ({cs_path}): {exc}") from exc

    if not isinstance(meta, dict):
        raise ModelIntegrityError("model_checksums.json must contain a JSON object.")

    files_map = meta.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raise ModelIntegrityError("model_checksums.json 'files' must be a non-empty object.")

    if "model.onnx" not in files_map or "tokenizer.json" not in files_map:
        raise ModelIntegrityError(
            "model_checksums.json must declare both 'model.onnx' and 'tokenizer.json'."
        )

    manifest_entries: list[dict[str, Any]] = []
    for rel_name, expected_sha in sorted(files_map.items()):
        if not isinstance(rel_name, str) or not rel_name or "/" in rel_name or "\\" in rel_name or ".." in rel_name:
            raise ModelIntegrityError(f"Illegal filename in model_checksums.json: {rel_name!r}")
        if not _is_valid_sha256(expected_sha):
            raise ModelIntegrityError(
                f"Invalid SHA-256 digest format for '{rel_name}' in model_checksums.json."
            )
        target = (resolved_dir / rel_name).resolve()
        if target.parent != resolved_dir or not target.exists() or not target.is_file():
            raise ModelIntegrityError(f"Declared model file missing: {target}")

        actual_sha = _sha256_file_streaming(target)
        if actual_sha.lower() != expected_sha.lower():
            raise ModelIntegrityError(
                f"SHA-256 mismatch for '{rel_name}': expected {expected_sha}, got {actual_sha}."
            )
        manifest_entries.append(
            {
                "filename": rel_name,
                "size_bytes": target.stat().st_size,
                "sha256": actual_sha,
            }
        )

    return meta, tuple(manifest_entries)


def _try_preload_cuda_dlls() -> None:
    """Preload NVIDIA CUDA/cuDNN runtime wheel DLLs bundled inside isolated .venv."""
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload(cuda=True, cudnn=True)
        except TypeError:
            try:
                preload()
            except Exception:
                pass
        except Exception:
            pass


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    f32 = np.asarray(vectors, dtype=np.float32)
    if f32.size == 0:
        return f32
    norms = np.linalg.norm(f32, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    return (f32 / safe_norms).astype("<f4", copy=False)


def _pool_hidden_states(
    hidden: np.ndarray,
    attention_mask: np.ndarray,
    pooling: str,
) -> np.ndarray:
    if hidden.ndim == 2:
        return hidden.astype(np.float32, copy=False)
    if hidden.ndim != 3:
        raise RuntimeError(f"Unexpected ONNX output rank: expected 2D or 3D, got shape {hidden.shape}")
    if pooling == "cls":
        return hidden[:, 0, :].astype(np.float32, copy=False)
    if pooling == "mean":
        mask = attention_mask.astype(np.float32)[..., None]
        summed = np.sum(hidden.astype(np.float32) * mask, axis=1)
        counts = np.maximum(np.sum(mask, axis=1), 1e-12)
        return (summed / counts).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported pooling strategy: {pooling!r}")


class OnnxEmbeddingEngine:
    """Offline ONNX Runtime embedding engine with pre-load SHA-256 & CUDA verification."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        checksums_path: Path | None = None,
        requested_backend: str = "cuda",
        intra_op_num_threads: int = 4,
        strict_backend: bool = False,
        max_length: int = 512,
        pooling_override: str | None = None,
    ) -> None:
        self.model_dir = (model_dir or default_model_dir()).resolve()
        self.max_length = max(8, min(int(max_length), 8192))

        meta, model_manifest = verify_model_directory(
            self.model_dir,
            checksums_path=checksums_path,
        )
        self.model_id = str(meta.get("model_id", "BAAI/bge-m3"))
        self.dimensions = int(meta.get("dimensions", 1024))
        self.pooling = str(pooling_override or meta.get("pooling", "cls")).lower()
        if self.pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling mode '{self.pooling}'; expected 'cls' or 'mean'.")

        tokenizer_path = self.model_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = 1
        pad_token = "<pad>"
        # Respect tokenizer's own padding config if present, else detect <pad> / [PAD]
        if self.tokenizer.padding is not None:
            pad_id = int(self.tokenizer.padding.get("pad_id", pad_id))
            pad_token = str(self.tokenizer.padding.get("pad_token", pad_token))
        else:
            for candidate in ("<pad>", "[PAD]"):
                tid = self.tokenizer.token_to_id(candidate)
                if tid is not None:
                    pad_id = int(tid)
                    pad_token = candidate
                    break
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        want_cuda = requested_backend.lower() in ("cuda", "gpu", "nvidia")
        if want_cuda:
            _try_preload_cuda_dlls()

        available_providers = tuple(ort.get_available_providers())
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = max(1, int(intra_op_num_threads))
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers_to_request: list[str]
        if want_cuda and "CUDAExecutionProvider" in available_providers:
            providers_to_request = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers_to_request = ["CPUExecutionProvider"]

        onnx_path = self.model_dir / "model.onnx"
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=providers_to_request,
        )
        active_providers = tuple(self.session.get_providers())
        cuda_verified = "CUDAExecutionProvider" in active_providers

        fallback_reason: str | None = None
        if want_cuda and not cuda_verified:
            fallback_reason = (
                "CUDAExecutionProvider requested but not active after session init; "
                f"available={list(available_providers)}, active={list(active_providers)}"
            )
            if strict_backend:
                raise RuntimeError(f"Strict backend mode enabled: {fallback_reason}")

        actual_backend = "cuda" if cuda_verified else "cpu"
        self._input_names = tuple(inp.name for inp in self.session.get_inputs())
        self._output_names = tuple(out.name for out in self.session.get_outputs())

        self.audit = EmbeddingBackendAudit(
            requested_backend=requested_backend,
            actual_backend=actual_backend,
            cuda_verified=cuda_verified,
            available_providers=available_providers,
            active_providers=active_providers,
            model_id=self.model_id,
            dimensions=self.dimensions,
            pooling=self.pooling,
            model_manifest=model_manifest,
            checksums_verified=True,
            onnxruntime_version=getattr(ort, "__version__", "unknown"),
            intra_op_num_threads=max(1, int(intra_op_num_threads)),
            fallback_reason=fallback_reason,
        )

    def _select_output_index(self) -> int:
        for idx, name in enumerate(self._output_names):
            lower = name.lower()
            if lower in ("dense_vecs", "sentence_embedding", "last_hidden_state", "embeddings"):
                return idx
        return 0

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        cancel_check: Callable[[], bool] | None = None,
    ) -> EmbeddingBatchResult:
        """Embed a sequence of non-empty texts in batches with cooperative cancellation."""
        if not texts:
            return EmbeddingBatchResult(
                vectors=np.empty((0, self.dimensions), dtype="<f4"),
                token_counts=(),
            )

        bs = max(1, int(batch_size))
        all_vectors: list[np.ndarray] = []
        all_token_counts: list[int] = []
        out_idx = self._select_output_index()
        out_name = self._output_names[out_idx]

        for start in range(0, len(texts), bs):
            if cancel_check is not None and cancel_check():
                raise EmbeddingCancelledError(
                    f"Cancelled before embedding batch starting at index {start}."
                )

            batch_texts = list(texts[start : start + bs])
            encodings = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
            token_counts = [int(np.sum(row)) for row in attention_mask]

            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            raw_out = self.session.run([out_name], feed)[0]
            pooled = _pool_hidden_states(raw_out, attention_mask, self.pooling)
            if pooled.shape[1] != self.dimensions:
                raise RuntimeError(
                    f"Model output dimension mismatch: expected {self.dimensions}, got {pooled.shape[1]}."
                )
            normalized = _l2_normalize(pooled)
            if not np.isfinite(normalized).all():
                raise RuntimeError("ONNX model produced NaN or Inf embedding values.")

            all_vectors.append(normalized)
            all_token_counts.extend(token_counts)

        stacked = np.vstack(all_vectors).astype("<f4", copy=False)
        return EmbeddingBatchResult(
            vectors=stacked,
            token_counts=tuple(all_token_counts),
        )
