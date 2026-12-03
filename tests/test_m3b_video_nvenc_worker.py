"""M3-B NVENC Hardware Video Encode Worker & GPU_ENCODE Arbitration test suite.

Covers:
1. Core OS GPU_ENCODE activation (decoupled from GPU_COMPUTE, session cap=2, Fail-Closed when unsupported)
2. Live hardware RTX 4060 NVENC end-to-end transcode (h264_nvenc) with SHA-256 atomic output
3. CPU fallback transcode (libx264) when GPU is unavailable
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
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "workers"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from localgpu_os.application.vram_gate import VramGate  # noqa: E402
from localgpu_os.domain.enums import (  # noqa: E402
    ComputeBackend,
    ErrorCode,
    ResourceClass,
    SensorStatus,
)
from localgpu_os.domain.hardware import HardwareProfile, HardwareSnapshot  # noqa: E402
from localgpu_os.domain.lease import ResourceRequest  # noqa: E402
from localgpu_os.infrastructure.clock import SystemClock  # noqa: E402
from localgpu_os.sdk import LocalGpuClient  # noqa: E402


class _MockDetector:
    def __init__(self, clock: SystemClock, nvenc_supported: bool = True, cuda: bool = True) -> None:
        self._clock = clock
        self._nvenc = nvenc_supported
        self._cuda = cuda

    def probe(self, device_index: int = 0) -> tuple[HardwareProfile, HardwareSnapshot]:
        backends = (ComputeBackend.CUDA, ComputeBackend.CPU_INT8) if self._cuda else (ComputeBackend.CPU_INT8,)
        profile = HardwareProfile(
            device_id=f"gpu:{device_index}" if self._cuda else "cpu",
            vendor="NVIDIA" if self._cuda else "CPU",
            device_name="Mock RTX 4060" if self._cuda else "CPU Only",
            architecture="Ada Lovelace" if self._cuda else None,
            compute_capability="8.9" if self._cuda else None,
            driver_version="572.00" if self._cuda else None,
            total_vram_mib=8188 if self._cuda else None,
            nvenc_supported=self._nvenc if self._cuda else False,
            temperature_support=self._cuda,
            backend_support=backends,
        )
        snap = HardwareSnapshot(
            device_id=profile.device_id,
            observed_at=self._clock.utc_now_iso(),
            observed_monotonic=self._clock.monotonic(),
            freshness_ttl_seconds=30.0,
            available_vram_mib=7200 if self._cuda else None,
            external_vram_mib=0 if self._cuda else None,
            temperature_c=45 if self._cuda else None,
            utilization_percent=5 if self._cuda else None,
            sensor_status=SensorStatus.OK if self._cuda else SensorStatus.UNAVAILABLE,
        )
        return profile, snap


def _generate_test_video(ffmpeg_bin: str, out_path: Path) -> None:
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
            "testsrc2=size=640x360:rate=24:duration=1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        shell=False,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to generate synthetic test video: {proc.stderr}")


class TestM3BVideoNvencWorker(unittest.TestCase):
    def test_gpu_encode_decoupled_from_gpu_compute_and_session_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = SystemClock()
            gate = VramGate(state_dir=Path(tmp) / "state", detector=_MockDetector(clock, nvenc_supported=True), clock=clock)

            # 1. Acquire GPU_COMPUTE slot (OCR / LLM / Embedding)
            d_compute = gate.acquire_lease(
                owner_id="ocr_worker",
                requests=[
                    ResourceRequest(ResourceClass.GPU_COMPUTE, 1, "slot", exclusive=True),
                    ResourceRequest(ResourceClass.GPU_MEMORY, 2048, "MiB", exclusive=False),
                ],
            )
            self.assertTrue(d_compute.admitted)

            # 2. Concurrently acquire 2 GPU_ENCODE sessions (decoupled from GPU_COMPUTE)
            d_enc1 = gate.acquire_lease(
                owner_id="nvenc_1",
                requests=[
                    ResourceRequest(ResourceClass.GPU_ENCODE, 1, "session", exclusive=False),
                    ResourceRequest(ResourceClass.GPU_MEMORY, 512, "MiB", exclusive=False),
                ],
            )
            self.assertTrue(d_enc1.admitted, msg=d_enc1.warnings)

            d_enc2 = gate.acquire_lease(
                owner_id="nvenc_2",
                requests=[
                    ResourceRequest(ResourceClass.GPU_ENCODE, 1, "session", exclusive=False),
                    ResourceRequest(ResourceClass.GPU_MEMORY, 512, "MiB", exclusive=False),
                ],
            )
            self.assertTrue(d_enc2.admitted, msg=d_enc2.warnings)

            # 3. 3rd GPU_ENCODE session must be rejected with VRAM_LOCK_TIMEOUT
            d_enc3 = gate.acquire_lease(
                owner_id="nvenc_3",
                requests=[
                    ResourceRequest(ResourceClass.GPU_ENCODE, 1, "session", exclusive=False),
                    ResourceRequest(ResourceClass.GPU_MEMORY, 512, "MiB", exclusive=False),
                ],
            )
            self.assertFalse(d_enc3.admitted)
            self.assertIn(ErrorCode.VRAM_LOCK_TIMEOUT, d_enc3.error_codes)

    def test_gpu_encode_fail_closed_when_nvenc_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = SystemClock()
            gate = VramGate(state_dir=Path(tmp) / "state", detector=_MockDetector(clock, nvenc_supported=False), clock=clock)
            d = gate.acquire_lease(
                owner_id="nvenc_unsupported",
                requests=[
                    ResourceRequest(ResourceClass.GPU_ENCODE, 1, "session", exclusive=False),
                    ResourceRequest(ResourceClass.GPU_MEMORY, 512, "MiB", exclusive=False),
                ],
            )
            self.assertFalse(d.admitted)
            self.assertIn(ErrorCode.HARDWARE_UNVERIFIED, d.error_codes)

    def test_live_nvenc_and_cpu_fallback_transcode(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg is not installed on PATH.")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            inputs_dir.mkdir()
            sample_mp4 = inputs_dir / "clip.mp4"
            _generate_test_video(ffmpeg_bin, sample_mp4)

            # Part A: CPU fallback path (deterministic without requiring physical GPU)
            clock = SystemClock()
            cpu_client = LocalGpuClient(
                workers_dir=WORKERS_DIR,
                state_dir=root / "state_cpu",
                work_root=root / "work_cpu",
                detector=_MockDetector(clock, nvenc_supported=False, cuda=False),
                clock=clock,
            )
            out_cpu = root / "out_cpu"
            res_cpu = cpu_client.run_worker(
                worker_id="video_nvenc",
                input_manifest={"files": [{"path": str(sample_mp4)}]},
                allowed_root=inputs_dir,
                allow_cpu_fallback=True,
                extra_args=["--output-dir", str(out_cpu), "--job-id", "cpu_fb", "--codec", "h264"],
            )
            self.assertEqual(res_cpu.status, "SUCCEEDED", msg=f"stderr={res_cpu.stderr} warnings={res_cpu.warnings}")
            self.assertTrue(res_cpu.used_cpu_fallback)
            meta_cpu = json.loads((out_cpu / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_cpu["encoder_used"], "libx264")
            self.assertFalse(meta_cpu["nvenc_verified"])

            # Part B: Live NVIDIA NVENC hardware verification (runs on RTX 4060 host)
            live_client = LocalGpuClient(
                workers_dir=WORKERS_DIR,
                state_dir=root / "state_gpu",
                work_root=root / "work_gpu",
            )
            doc = live_client.doctor()
            if doc.profile.nvenc_supported and doc.decision.gpu_admission_allowed:
                out_gpu = root / "out_gpu"
                res_gpu = live_client.run_worker(
                    worker_id="video_nvenc",
                    input_manifest={"files": [{"path": str(sample_mp4)}]},
                    allowed_root=inputs_dir,
                    extra_args=[
                        "--output-dir",
                        str(out_gpu),
                        "--job-id",
                        "live_nvenc_01",
                        "--codec",
                        "h264",
                        "--preset",
                        "p4",
                        "--cq",
                        "24",
                        "--strict-backend",
                    ],
                )
                self.assertEqual(res_gpu.status, "SUCCEEDED", msg=f"stderr={res_gpu.stderr} warnings={res_gpu.warnings}")
                meta_gpu = json.loads((out_gpu / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta_gpu["encoder_used"], "h264_nvenc")
                self.assertTrue(meta_gpu["nvenc_verified"])
                manifest_gpu = json.loads((out_gpu / "manifest.json").read_text(encoding="utf-8"))
                out_file = out_gpu / manifest_gpu["items"][0]["output_file"]
                self.assertTrue(out_file.exists())
                self.assertEqual(
                    manifest_gpu["items"][0]["sha256"],
                    hashlib.sha256(out_file.read_bytes()).hexdigest(),
                )

    def test_ast_security_invariants(self) -> None:
        for py_file in (WORKERS_DIR / "video_nvenc" / "video_nvenc_worker").rglob("*.py"):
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
