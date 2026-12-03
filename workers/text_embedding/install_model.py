"""INSTALL_PHASE helper to download offline BGE-M3 ONNX weights and write model_checksums.json.

This script is strictly an INSTALL_PHASE tool and is NEVER invoked during RUNTIME_OFFLINE execution.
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

# Avoid Windows hf-xet hang and noisy symlink warning during INSTALL_PHASE
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import HfApi, hf_hub_download


# Curated ONNX model profiles (MIT license for BAAI/bge-m3)
PROFILES: dict[str, dict[str, object]] = {
    "bge-m3-fp16": {
        "model_id": "BAAI/bge-m3",
        "hf_repo": "Xenova/bge-m3",
        "onnx_remote": "onnx/model_fp16.onnx",
        "onnx_data_remote": "onnx/model_fp16.onnx_data",
        "tokenizer_remote": "tokenizer.json",
        "dimensions": 1024,
        "pooling": "cls",
        "precision": "fp16",
    },
    "bge-m3-int8": {
        "model_id": "BAAI/bge-m3",
        "hf_repo": "Xenova/bge-m3",
        "onnx_remote": "onnx/model_quantized.onnx",
        "onnx_data_remote": None,
        "tokenizer_remote": "tokenizer.json",
        "dimensions": 1024,
        "pooling": "cls",
        "precision": "int8",
    },
}


def _sha256_streaming(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="INSTALL_PHASE: Download offline ONNX BGE-M3 weights and generate SHA-256 manifest."
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="bge-m3-fp16",
        help="Model quantization profile to install (default: bge-m3-fp16)",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "bge-m3",
        help="Destination directory for offline model files",
    )
    args = parser.parse_args(argv)

    profile = PROFILES[args.profile]
    hf_repo = str(profile["hf_repo"])
    target_dir = args.target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INSTALL_PHASE] Inspecting HuggingFace repo '{hf_repo}' for profile '{args.profile}'...")
    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=hf_repo))

    onnx_remote = str(profile["onnx_remote"])
    if onnx_remote not in repo_files:
        raise FileNotFoundError(
            f"Expected '{onnx_remote}' in {hf_repo}, available onnx files: "
            f"{sorted(f for f in repo_files if 'onnx' in f)}"
        )

    # Download ONNX graph
    print(f"  -> Downloading {onnx_remote} ...")
    cached_onnx = Path(hf_hub_download(repo_id=hf_repo, filename=onnx_remote))
    dest_onnx = target_dir / "model.onnx"
    shutil.copy2(cached_onnx, dest_onnx)

    declared_files: list[Path] = [dest_onnx]

    # Download external data file if present in repo (keep original filename referenced by ONNX graph)
    onnx_data_remote = profile["onnx_data_remote"]
    if isinstance(onnx_data_remote, str) and onnx_data_remote in repo_files:
        data_name = Path(onnx_data_remote).name
        print(f"  -> Downloading external weights {onnx_data_remote} ...")
        cached_data = Path(hf_hub_download(repo_id=hf_repo, filename=onnx_data_remote))
        dest_data = target_dir / data_name
        shutil.copy2(cached_data, dest_data)
        declared_files.append(dest_data)

    # Download tokenizer.json
    tok_remote = str(profile["tokenizer_remote"])
    print(f"  -> Downloading {tok_remote} ...")
    cached_tok = Path(hf_hub_download(repo_id=hf_repo, filename=tok_remote))
    dest_tok = target_dir / "tokenizer.json"
    shutil.copy2(cached_tok, dest_tok)
    declared_files.append(dest_tok)

    # Compute SHA-256 manifest
    print("[INSTALL_PHASE] Computing SHA-256 checksums ...")
    checksums: dict[str, str] = {}
    for file_path in declared_files:
        digest = _sha256_streaming(file_path)
        checksums[file_path.name] = digest
        print(f"  - {file_path.name}: {file_path.stat().st_size / (1024 * 1024):.2f} MiB | {digest[:16]}...")

    manifest = {
        "schema_version": "1.0",
        "model_id": str(profile["model_id"]),
        "profile": args.profile,
        "hf_repo": hf_repo,
        "precision": str(profile["precision"]),
        "dimensions": int(profile["dimensions"]),
        "pooling": str(profile["pooling"]),
        "installed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": checksums,
    }
    manifest_path = target_dir / "model_checksums.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[INSTALL_PHASE] Ready! Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
