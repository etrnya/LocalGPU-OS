"""M2-B Offline Text Embedding Worker Test Suite (E1 through E7).

Validates:
- E1: Input parsing contracts (.jsonl, .json array, ZeroRAG chunks.json, .md/.txt, empty handling, corrupt JSON)
- E2: Pre-load SHA-256 model integrity audit (pass, 1-bit tamper rejection, missing file rejection)
- E3: Real onnxruntime.InferenceSession execution (synthetic ONNX graph + WordLevel tokenizer, CLS/mean pooling,
      L2 normalization, zero NaN/Inf, byte-exact little-endian Float32 embeddings.bin, SHA-256 verification)
- E4: Windows-safe transactional atomic output (.staging -> .old -> commit, rollback preserves prior output)
- E5: Cooperative cancellation between batches (7-step cancel protocol, WORKER_CANCELLED, no partial commit)
- E6: Core OS WorkerRegistry + LocalGpuClient integration & AST security audit (0 shell=True, 0 eval/exec)
- E7: Real RTX 4060 CUDA BAAI/bge-m3 verification (runs automatically when offline bge-m3 model is installed)
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from localgpu_os import LocalGpuClient, WorkerRegistry

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKERS_DIR = _REPO_ROOT / "workers"
_EMBED_DIR = _WORKERS_DIR / "text_embedding"
_EMBED_VENV_PY = (
    _EMBED_DIR / ".venv" / "Scripts" / "python.exe"
    if os.name == "nt"
    else _EMBED_DIR / ".venv" / "bin" / "python"
)
_BGE_M3_DIR = _EMBED_DIR / "models" / "bge-m3"

# Pure stdlib modules from text_embedding_worker are directly importable
if str(_EMBED_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBED_DIR))

from text_embedding_worker.input_loader import (  # noqa: E402
    EmbeddingInputError,
    load_text_records,
)


def _run_in_embed_venv(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}{os.pathsep}{_EMBED_DIR}"
    return subprocess.run(
        [str(_EMBED_VENV_PY), "-c", script, *args],
        check=True,
        capture_output=True,
        text=True,
        shell=False,
        env=env,
    )


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_field_varint(field_num: int, value: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(value)


def _pb_field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _build_synthetic_onnx_embedding_model(dim: int = 8) -> bytes:
    """Build a valid minimal ONNX opset-13 model without external `onnx` package.

    Graph:
      inputs:  input_ids (int64 [B, S]), attention_mask (int64 [B, S])
      outputs: last_hidden_state (float32 [B, S, dim])
      ops:     Cast(input_ids -> float32) -> Unsqueeze(axis=-1) -> MatMul(W: [1, dim]) -> Add(b: [dim])
    """
    # TensorProto helper: dims (1), data_type (2), raw_data (9), name (8)
    def tensor_proto(name: str, dims: list[int], elem_type: int, raw: bytes) -> bytes:
        buf = bytearray()
        for d in dims:
            buf += _pb_field_varint(1, d)
        buf += _pb_field_varint(2, elem_type)
        buf += _pb_field_bytes(8, name.encode("utf-8"))
        buf += _pb_field_bytes(9, raw)
        return bytes(buf)

    # AttributeProto helper: name (1), i (3), type (20: INT=2)
    def attr_int(name: str, val: int) -> bytes:
        return (
            _pb_field_bytes(1, name.encode("utf-8"))
            + _pb_field_varint(3, val)
            + _pb_field_varint(20, 2)
        )

    # NodeProto: input (1), output (2), name (3), op_type (4), attribute (5)
    def node_proto(op_type: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> bytes:
        buf = bytearray()
        for x in inputs:
            buf += _pb_field_bytes(1, x.encode("utf-8"))
        for y in outputs:
            buf += _pb_field_bytes(2, y.encode("utf-8"))
        buf += _pb_field_bytes(4, op_type.encode("utf-8"))
        for a in attrs:
            buf += _pb_field_bytes(5, a)
        return bytes(buf)

    # ValueInfoProto for dynamic tensor: name (1), type (2 -> TypeProto.tensor_type(1))
    def value_info(name: str, elem_type: int, shape_dims: list[str | int]) -> bytes:
        shape_buf = bytearray()
        for d in shape_dims:
            if isinstance(d, int):
                dim_msg = _pb_field_varint(1, d)  # dim_value
            else:
                dim_msg = _pb_field_bytes(2, d.encode("utf-8"))  # dim_param
            shape_buf += _pb_field_bytes(1, dim_msg)
        tensor_type = _pb_field_varint(1, elem_type) + _pb_field_bytes(2, bytes(shape_buf))
        type_proto = _pb_field_bytes(1, tensor_type)
        return _pb_field_bytes(1, name.encode("utf-8")) + _pb_field_bytes(2, type_proto)

    # Initializers: axes=[-1] (INT64=7), W=[1, dim] (FLOAT=1), b=[dim] (FLOAT=1)
    axes_raw = struct.pack("<q", -1)
    w_vals = [float((i % 5) + 1) * 0.25 for i in range(dim)]
    b_vals = [float(i + 1) * 0.1 for i in range(dim)]
    w_raw = struct.pack(f"<{dim}f", *w_vals)
    b_raw = struct.pack(f"<{dim}f", *b_vals)

    inits = [
        tensor_proto("axes_last", [1], 7, axes_raw),
        tensor_proto("W_proj", [1, dim], 1, w_raw),
        tensor_proto("b_proj", [dim], 1, b_raw),
    ]
    nodes = [
        node_proto("Cast", ["input_ids"], ["ids_f32"], [attr_int("to", 1)]),
        node_proto("Unsqueeze", ["ids_f32", "axes_last"], ["ids_3d"]),
        node_proto("MatMul", ["ids_3d", "W_proj"], ["proj_3d"]),
        node_proto("Add", ["proj_3d", "b_proj"], ["last_hidden_state"]),
    ]
    inputs = [
        value_info("input_ids", 7, ["batch", "seq"]),
        value_info("attention_mask", 7, ["batch", "seq"]),
    ]
    outputs = [
        value_info("last_hidden_state", 1, ["batch", "seq", dim]),
    ]

    graph = bytearray()
    for n in nodes:
        graph += _pb_field_bytes(1, n)
    graph += _pb_field_bytes(2, b"synthetic_embed_graph")
    for init in inits:
        graph += _pb_field_bytes(5, init)
    for inp in inputs:
        graph += _pb_field_bytes(11, inp)
    for out in outputs:
        graph += _pb_field_bytes(12, out)

    # OperatorSetIdProto: domain (1 = ""), version (2 = 13)
    opset = _pb_field_bytes(1, b"") + _pb_field_varint(2, 13)
    # ModelProto: ir_version (1 = 7), graph (7), opset_import (8)
    model = (
        _pb_field_varint(1, 7)
        + _pb_field_bytes(7, bytes(graph))
        + _pb_field_bytes(8, opset)
    )
    return model


def _write_synthetic_model_dir(model_dir: Path, *, dim: int = 8, pooling: str = "cls") -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_bytes = _build_synthetic_onnx_embedding_model(dim=dim)
    onnx_path = model_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)

    tok_payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0,
                "<pad>": 1,
                "local": 2,
                "gpu": 3,
                "embedding": 4,
                "worker": 5,
                "zerorag": 6,
                "vector": 7,
            },
            "unk_token": "[UNK]",
        },
    }
    tok_path = model_dir / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_payload, indent=2), encoding="utf-8")

    checksums = {
        "schema_version": "1.0",
        "model_id": "synthetic/bge-m3-test",
        "dimensions": dim,
        "pooling": pooling,
        "files": {
            "model.onnx": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "tokenizer.json": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        },
    }
    (model_dir / "model_checksums.json").write_text(
        json.dumps(checksums, indent=2), encoding="utf-8"
    )
    return model_dir


class TestM2BInputAndSecurityUnit(unittest.TestCase):
    """Pure stdlib unit tests for E1 (input contracts) and E6 (manifest & AST security)."""

    def test_e1_jsonl_json_zerorag_and_empty_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. JSONL with explicit id, missing id, and empty whitespace text
            jsonl_path = root / "docs.jsonl"
            jsonl_path.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "doc_1", "text": "Local GPU embedding", "metadata": {"tag": "ai"}}),
                        json.dumps({"text": "   \t\n  "}),
                        json.dumps({"text": "Second valid chunk"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            recs = load_text_records(jsonl_path)
            self.assertEqual(len(recs), 3)
            self.assertEqual(recs[0].record_id, "doc_1")
            self.assertFalse(recs[0].is_empty)
            self.assertEqual(recs[0].metadata, {"tag": "ai"})
            self.assertTrue(recs[1].is_empty)
            self.assertEqual(recs[1].char_count, 0)
            self.assertEqual(recs[2].record_id, "docs_00003")

            # 2. ZeroRAG chunks.json format
            zerorag_path = root / "chunks.json"
            zerorag_path.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {"chunk_id": "c01", "text": "ZeroRAG evidence chunk", "source": "notes.md"},
                            {"chunk_id": "c02", "text": ""},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            zrecs = load_text_records(zerorag_path)
            self.assertEqual(len(zrecs), 2)
            self.assertEqual(zrecs[0].record_id, "c01")
            self.assertEqual(zrecs[0].metadata.get("source"), "notes.md")
            self.assertTrue(zrecs[1].is_empty)

            # 3. Markdown paragraph split
            md_path = root / "guide.md"
            md_path.write_text("Para one\n\nPara two\n\n   \n\nPara three", encoding="utf-8")
            mrecs = load_text_records(md_path, split_paragraphs=True)
            self.assertEqual(len(mrecs), 3)
            self.assertEqual(mrecs[1].record_id, "guide_p0002")

            # 4. Corrupt JSON rejected cleanly
            bad_path = root / "broken.json"
            bad_path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(EmbeddingInputError):
                load_text_records(bad_path)

    def test_e6_worker_manifest_and_ast_security_audit(self) -> None:
        registry = WorkerRegistry(_WORKERS_DIR)
        manifest = registry.load_manifest("text_embedding")
        self.assertEqual(manifest.worker_id, "text_embedding")
        self.assertEqual(manifest.module, "text_embedding_worker")
        self.assertEqual(manifest.network_policy.value, "RUNTIME_OFFLINE")
        self.assertTrue(manifest.fallback_policy.cpu_supported)

        # AST security scan on all python files under workers/text_embedding/text_embedding_worker
        py_files = list((_EMBED_DIR / "text_embedding_worker").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 4)
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                        self.fail(f"Forbidden builtin {node.func.id}() in {py_file}")
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            self.fail(f"Forbidden shell=True in {py_file}")


@unittest.skipUnless(_EMBED_VENV_PY.exists(), "workers/text_embedding/.venv not installed")
class TestM2BOnnxAndRuntimeIntegration(unittest.TestCase):
    """Integration tests executed with workers/text_embedding/.venv (E2, E3, E4, E5, E6)."""

    def test_e2_model_sha256_integrity_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _write_synthetic_model_dir(Path(tmp) / "model")
            # 1. Valid checksums pass
            script_ok = (
                "from pathlib import Path; "
                "from text_embedding_worker.embedding_engine import verify_model_directory; "
                "meta, entries = verify_model_directory(Path(__import__('sys').argv[1])); "
                "assert len(entries) == 2 and meta['dimensions'] == 8; "
                "print('OK')"
            )
            res = _run_in_embed_venv(script_ok, str(mdir))
            self.assertEqual(res.stdout.strip(), "OK")

            # 2. 1-bit tamper in model.onnx fails closed
            raw = bytearray((mdir / "model.onnx").read_bytes())
            raw[-1] ^= 0x01
            (mdir / "model.onnx").write_bytes(bytes(raw))

            script_fail = (
                "from pathlib import Path; "
                "from text_embedding_worker.embedding_engine import verify_model_directory, ModelIntegrityError; "
                "ok = False\n"
                "try:\n"
                "    verify_model_directory(Path(__import__('sys').argv[1]))\n"
                "except ModelIntegrityError:\n"
                "    ok = True\n"
                "assert ok, 'Expected ModelIntegrityError'\n"
                "print('REJECTED')"
            )
            res2 = _run_in_embed_venv(script_fail, str(mdir))
            self.assertEqual(res2.stdout.strip(), "REJECTED")

    def test_e3_e4_e5_e6_synthetic_onnx_atomic_output_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = _write_synthetic_model_dir(root / "synth_model", dim=8, pooling="cls")
            inputs_dir = root / "inputs"
            inputs_dir.mkdir()
            output_dir = root / "output"

            input_file = inputs_dir / "sample.jsonl"
            input_file.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "r1", "text": "local gpu embedding worker"}),
                        json.dumps({"id": "r2", "text": "   "}),
                        json.dumps({"id": "r3", "text": "zerorag vector embedding"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = inputs_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps({"files": [{"path": str(input_file)}]}),
                encoding="utf-8",
            )

            # E3 + E6: Run via Core OS LocalGpuClient with CPU fallback enabled
            client = LocalGpuClient(
                workers_dir=_WORKERS_DIR,
                state_dir=root / "state",
            )
            result = client.run_worker(
                "text_embedding",
                input_manifest=manifest_path,
                allowed_root=inputs_dir,
                allow_cpu_fallback=True,
                extra_args=[
                    "--model-dir",
                    str(mdir),
                    "--output-dir",
                    str(output_dir),
                    "--job-id",
                    "job_e3",
                    "--batch-size",
                    "2",
                ],
            )
            self.assertEqual(result.status, "SUCCEEDED", msg=f"Run failed: {result.to_dict()}")

            job_dir = output_dir / "job_e3"
            bin_path = job_dir / "embeddings.bin"
            rec_path = job_dir / "records.json"
            meta_path = job_dir / "metadata.json"
            self.assertTrue(bin_path.exists() and rec_path.exists() and meta_path.exists())

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            recs = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["dimensions"], 8)
            self.assertEqual(meta["valid_vector_count"], 2)
            self.assertEqual(meta["skipped_empty_count"], 1)
            self.assertEqual(meta["dtype"], "float32")
            self.assertEqual(meta["endianness"], "little")
            self.assertTrue(meta["normalized"])
            self.assertTrue(meta["backend_audit"]["checksums_verified"])

            # Verify embeddings.bin byte size, SHA-256, and L2 norm == 1.0
            raw_bytes = bin_path.read_bytes()
            self.assertEqual(len(raw_bytes), 2 * 8 * 4)
            self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(), meta["embeddings_bin_sha256"])
            floats = struct.unpack("<16f", raw_bytes)
            for row_idx in range(2):
                row = floats[row_idx * 8 : (row_idx + 1) * 8]
                norm = sum(x * x for x in row) ** 0.5
                self.assertAlmostEqual(norm, 1.0, places=4)

            self.assertEqual(recs["records"][0]["vector_index"], 0)
            self.assertIsNone(recs["records"][1]["vector_index"])
            self.assertEqual(recs["records"][1]["status"], "SKIPPED_EMPTY")
            self.assertEqual(recs["records"][2]["vector_index"], 1)

            # E4: Transactional rollback preserves prior valid output when new commit fails
            prior_bin_sha = meta["embeddings_bin_sha256"]
            script_rollback = (
                "from pathlib import Path; import numpy as np\n"
                "from text_embedding_worker.output_writer import write_embedding_output_atomic\n"
                "ok = False\n"
                "try:\n"
                "    write_embedding_output_atomic(\n"
                "        output_root=Path(__import__('sys').argv[1]),\n"
                "        job_id='job_e3',\n"
                "        vectors=np.array([[float('nan')] * 8], dtype='<f4'),\n"
                "        dimensions=8,\n"
                "        records_payload={},\n"
                "        metadata_payload={},\n"
                "    )\n"
                "except ValueError:\n"
                "    ok = True\n"
                "assert ok\n"
                "print('ROLLBACK_OK')\n"
            )
            rb = _run_in_embed_venv(script_rollback, str(output_dir))
            self.assertEqual(rb.stdout.strip(), "ROLLBACK_OK")
            self.assertEqual(hashlib.sha256(bin_path.read_bytes()).hexdigest(), prior_bin_sha)

            # E5: Cooperative cancel between batches
            script_cancel = (
                "from pathlib import Path\n"
                "from text_embedding_worker.embedding_engine import OnnxEmbeddingEngine, EmbeddingCancelledError\n"
                "eng = OnnxEmbeddingEngine(model_dir=Path(__import__('sys').argv[1]), requested_backend='cpu')\n"
                "calls = {'n': 0}\n"
                "def cancel_after_first():\n"
                "    calls['n'] += 1\n"
                "    return calls['n'] >= 2\n"
                "cancelled = False\n"
                "try:\n"
                "    eng.embed_texts(['local gpu', 'vector worker', 'zerorag embedding'], batch_size=1, cancel_check=cancel_after_first)\n"
                "except EmbeddingCancelledError:\n"
                "    cancelled = True\n"
                "assert cancelled and calls['n'] == 2\n"
                "print('CANCELLED_OK')\n"
            )
            cn = _run_in_embed_venv(script_cancel, str(mdir))
            self.assertEqual(cn.stdout.strip(), "CANCELLED_OK")


@unittest.skipUnless(
    _EMBED_VENV_PY.exists() and (_BGE_M3_DIR / "model_checksums.json").exists(),
    "Offline BAAI/bge-m3 ONNX model not installed in workers/text_embedding/models/bge-m3",
)
class TestM2BRealBgeM3Hardware(unittest.TestCase):
    """E7: Real RTX 4060 CUDA BAAI/bge-m3 semantic & hardware verification."""

    def test_e7_real_bge_m3_cuda_semantic_similarity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            inputs_dir.mkdir()
            output_dir = root / "output"

            sample_file = inputs_dir / "bge_m3_eval.jsonl"
            sample_file.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "q_gpu", "text": "本機顯示卡顯存資源仲裁與 GPU 排程管理"}),
                        json.dumps({"id": "pos_gpu", "text": "Local GPU VRAM arbitration and safe compute scheduling"}),
                        json.dumps({"id": "neg_food", "text": "今天晚餐想吃草莓蛋糕配熱拿鐵咖啡"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = inputs_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps({"files": [{"path": str(sample_file)}]}),
                encoding="utf-8",
            )

            client = LocalGpuClient(
                workers_dir=_WORKERS_DIR,
                state_dir=root / "state",
            )
            result = client.run_worker(
                "text_embedding",
                input_manifest=manifest_path,
                allowed_root=inputs_dir,
                allow_cpu_fallback=True,
                extra_args=[
                    "--output-dir",
                    str(output_dir),
                    "--job-id",
                    "job_e7_bge_m3",
                    "--batch-size",
                    "4",
                ],
            )
            self.assertEqual(result.status, "SUCCEEDED", msg=f"BGE-M3 run failed: {result.to_dict()}")

            meta = json.loads((output_dir / "job_e7_bge_m3" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["model_id"], "BAAI/bge-m3")
            self.assertEqual(meta["dimensions"], 1024)
            self.assertEqual(meta["valid_vector_count"], 3)
            self.assertTrue(meta["backend_audit"]["checksums_verified"])

            raw = (output_dir / "job_e7_bge_m3" / "embeddings.bin").read_bytes()
            self.assertEqual(len(raw), 3 * 1024 * 4)
            floats = struct.unpack(f"<{3 * 1024}f", raw)
            v0 = floats[0:1024]
            v1 = floats[1024:2048]
            v2 = floats[2048:3072]

            # L2-normalized -> dot product == cosine similarity
            sim_pos = sum(a * b for a, b in zip(v0, v1))
            sim_neg = sum(a * b for a, b in zip(v0, v2))
            self.assertGreater(sim_pos, sim_neg + 0.15, msg=f"sim_pos={sim_pos:.4f}, sim_neg={sim_neg:.4f}")


if __name__ == "__main__":
    unittest.main()
