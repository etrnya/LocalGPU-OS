"""M3-C Offline Speech ASR Worker test suite.

Covers:
1. SRT timestamp formatting & Markdown/SRT rendering
2. Real FFmpeg 16kHz mono PCM decode + end-to-end speech_asr 4-track atomic output + SHA-256 verification
3. Cooperative 7-step cancellation preserving previously committed output directory
4. AST security scan (0 shell=True, 0 eval(), 0 exec())
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "workers"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WORKERS_DIR / "speech_asr") not in sys.path:
    sys.path.insert(0, str(WORKERS_DIR / "speech_asr"))

from localgpu_os.domain.enums import ComputeBackend, SensorStatus  # noqa: E402
from localgpu_os.domain.hardware import HardwareProfile, HardwareSnapshot  # noqa: E402
from localgpu_os.infrastructure.clock import SystemClock  # noqa: E402
from localgpu_os.sdk import LocalGpuClient  # noqa: E402
from speech_asr_worker.runner import format_srt_timestamp  # noqa: E402


class _MockDetector:
    def __init__(self, clock: SystemClock) -> None:
        self._clock = clock

    def probe(self, device_index: int = 0) -> tuple[HardwareProfile, HardwareSnapshot]:
        profile = HardwareProfile(
            device_id=f"gpu:{device_index}",
            vendor="NVIDIA",
            device_name="Mock RTX 4060",
            architecture="Ada Lovelace",
            compute_capability="8.9",
            driver_version="572.00",
            total_vram_mib=8188,
            nvenc_supported=True,
            temperature_support=True,
            backend_support=(ComputeBackend.CUDA, ComputeBackend.CPU_INT8),
        )
        snap = HardwareSnapshot(
            device_id=profile.device_id,
            observed_at=self._clock.utc_now_iso(),
            observed_monotonic=self._clock.monotonic(),
            freshness_ttl_seconds=30.0,
            available_vram_mib=7000,
            external_vram_mib=0,
            temperature_c=46,
            utilization_percent=5,
            sensor_status=SensorStatus.OK,
        )
        return profile, snap


def _generate_test_audio(ffmpeg_bin: str, out_path: Path, duration_s: float = 2.0) -> None:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_s}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        shell=False,
        timeout=20.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to generate synthetic test audio: {proc.stderr}")


class TestM3CSpeechAsrWorker(unittest.TestCase):
    def test_srt_timestamp_format(self) -> None:
        self.assertEqual(format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(65.432), "00:01:05,432")
        self.assertEqual(format_srt_timestamp(3661.005), "01:01:01,005")

    def test_e2e_ffmpeg_decode_and_four_track_atomic_output(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg is not installed on PATH.")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            inputs_dir.mkdir()
            sample_mp3 = inputs_dir / "lecture.mp3"
            _generate_test_audio(ffmpeg_bin, sample_mp3, duration_s=2.0)

            out_dir = root / "out" / "asr_001"
            clock = SystemClock()
            client = LocalGpuClient(
                workers_dir=WORKERS_DIR,
                state_dir=root / "state",
                work_root=root / "work",
                detector=_MockDetector(clock),
                clock=clock,
            )
            res = client.run_worker(
                worker_id="speech_asr",
                input_manifest={"files": [{"path": str(sample_mp3)}]},
                allowed_root=inputs_dir,
                extra_args=[
                    "--output-dir",
                    str(out_dir),
                    "--job-id",
                    "asr_e2e_01",
                    "--backend",
                    "mock",
                    "--language",
                    "zh",
                ],
            )
            self.assertEqual(res.status, "SUCCEEDED", msg=f"stderr={res.stderr} warnings={res.warnings}")
            for fname in ("transcript.json", "transcript.srt", "transcript.md", "metadata.json"):
                self.assertTrue((out_dir / fname).exists(), msg=f"Missing {fname}")

            t_json = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(t_json["total_audio_seconds"], 1.9)
            self.assertEqual(len(t_json["files"]), 1)

            srt_text = (out_dir / "transcript.srt").read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 -->", srt_text)

            meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(
                meta["artifacts"]["transcript_srt"]["sha256"],
                hashlib.sha256((out_dir / "transcript.srt").read_bytes()).hexdigest(),
            )

    def test_cooperative_cancel_preserves_existing_output(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg is not installed on PATH.")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            inputs_dir.mkdir()
            sample_mp3 = inputs_dir / "long_clip.mp3"
            _generate_test_audio(ffmpeg_bin, sample_mp3, duration_s=5.0)

            out_dir = root / "out" / "preserved"
            out_dir.mkdir(parents=True)
            sentinel = out_dir / "sentinel.txt"
            sentinel.write_text("PREVIOUS_VALID_TRANSCRIPT", encoding="utf-8")

            cancel_event = threading.Event()
            timer = threading.Timer(0.6, cancel_event.set)
            timer.start()
            try:
                clock = SystemClock()
                client = LocalGpuClient(
                    workers_dir=WORKERS_DIR,
                    state_dir=root / "state",
                    work_root=root / "work",
                    detector=_MockDetector(clock),
                    clock=clock,
                )
                res = client.run_worker(
                    worker_id="speech_asr",
                    input_manifest={"files": [{"path": str(sample_mp3)}]},
                    allowed_root=inputs_dir,
                    cancel_event=cancel_event,
                    extra_args=[
                        "--output-dir",
                        str(out_dir),
                        "--backend",
                        "mock",
                        "--mock-delay",
                        "0.35",
                    ],
                )
            finally:
                timer.cancel()

            self.assertEqual(res.status, "CANCELLED")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "PREVIOUS_VALID_TRANSCRIPT")

    def test_ast_security_invariants(self) -> None:
        for py_file in (WORKERS_DIR / "speech_asr" / "speech_asr_worker").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                        self.fail(f"Disallowed {node.func.id}() in {py_file}")
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            self.fail(f"Disallowed shell=True in {py_file}")


if __name__ == "__main__":
    unittest.main()
