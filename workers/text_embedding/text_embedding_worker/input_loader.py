"""Strict input parser for text_embedding worker (.jsonl, .json, ZeroRAG chunks, .txt, .md)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = frozenset({".jsonl", ".json", ".txt", ".md"})


class EmbeddingInputError(ValueError):
    """Raised when an input file violates the text_embedding input contract."""


@dataclass(frozen=True)
class TextRecord:
    record_id: str
    text: str
    source_file: str
    char_count: int
    text_sha256: str
    is_empty: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def _make_record(
    record_id: str,
    raw_text: Any,
    source_file: str,
    metadata: dict[str, Any] | None = None,
) -> TextRecord:
    if raw_text is None:
        text = ""
    elif isinstance(raw_text, str):
        text = raw_text
    else:
        raise EmbeddingInputError(
            f"Record '{record_id}' in {source_file}: 'text' must be a string, got {type(raw_text).__name__}."
        )
    stripped = text.strip()
    is_empty = len(stripped) == 0
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta = dict(metadata) if isinstance(metadata, dict) else {}
    return TextRecord(
        record_id=record_id,
        text=text,
        source_file=source_file,
        char_count=len(stripped),
        text_sha256=digest,
        is_empty=is_empty,
        metadata=meta,
    )


def _extract_id(obj: dict[str, Any], fallback_id: str) -> str:
    for key in ("id", "chunk_id", "record_id"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return str(val)
    return fallback_id


def _extract_metadata(obj: dict[str, Any]) -> dict[str, Any]:
    explicit = obj.get("metadata")
    if isinstance(explicit, dict):
        return dict(explicit)
    # Preserve common lightweight ZeroRAG fields if no explicit metadata dict is provided
    extra: dict[str, Any] = {}
    for key in ("source", "source_id", "title", "page", "section", "doc_id"):
        if key in obj and obj[key] is not None:
            extra[key] = obj[key]
    return extra


def load_text_records(
    source_path: Path,
    *,
    split_paragraphs: bool = False,
) -> list[TextRecord]:
    """Load structured TextRecord items from a supported local file."""
    if not source_path.exists() or not source_path.is_file():
        raise EmbeddingInputError(f"Input file does not exist: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise EmbeddingInputError(
            f"Unsupported file extension '{suffix}' for {source_path.name}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    raw_content = source_path.read_text(encoding="utf-8")
    stem = source_path.stem

    if suffix == ".jsonl":
        records: list[TextRecord] = []
        for line_no, raw_line in enumerate(raw_content.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EmbeddingInputError(
                    f"Invalid JSON at {source_path.name}:{line_no}: {exc.msg}"
                ) from exc
            if not isinstance(obj, dict):
                raise EmbeddingInputError(
                    f"Expected JSON object at {source_path.name}:{line_no}, got {type(obj).__name__}."
                )
            if "text" not in obj:
                raise EmbeddingInputError(
                    f"Missing required 'text' field at {source_path.name}:{line_no}."
                )
            rec_id = _extract_id(obj, f"{stem}_{line_no:05d}")
            records.append(
                _make_record(
                    record_id=rec_id,
                    raw_text=obj["text"],
                    source_file=source_path.name,
                    metadata=_extract_metadata(obj),
                )
            )
        return records

    if suffix == ".json":
        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise EmbeddingInputError(f"Invalid JSON in {source_path.name}: {exc.msg}") from exc

        items: list[Any]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and isinstance(payload.get("chunks"), list):
            items = payload["chunks"]
        elif isinstance(payload, dict) and "text" in payload:
            items = [payload]
        else:
            raise EmbeddingInputError(
                f"JSON in {source_path.name} must be a list of objects, "
                "a dict with 'chunks' list, or a single object containing 'text'."
            )

        records = []
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise EmbeddingInputError(
                    f"Item #{idx} in {source_path.name} must be a JSON object, got {type(item).__name__}."
                )
            if "text" not in item:
                raise EmbeddingInputError(
                    f"Item #{idx} in {source_path.name} is missing required 'text' field."
                )
            rec_id = _extract_id(item, f"{stem}_{idx:05d}")
            records.append(
                _make_record(
                    record_id=rec_id,
                    raw_text=item["text"],
                    source_file=source_path.name,
                    metadata=_extract_metadata(item),
                )
            )
        return records

    # .txt or .md
    if split_paragraphs:
        paragraphs = [p for p in raw_content.replace("\r\n", "\n").split("\n\n")]
        records = []
        for idx, para in enumerate(paragraphs, start=1):
            if not para.strip():
                continue
            records.append(
                _make_record(
                    record_id=f"{stem}_p{idx:04d}",
                    raw_text=para,
                    source_file=source_path.name,
                    metadata={"paragraph_index": idx},
                )
            )
        return records

    return [
        _make_record(
            record_id=stem,
            raw_text=raw_content,
            source_file=source_path.name,
            metadata={},
        )
    ]
