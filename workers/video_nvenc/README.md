# 🎬 `video_nvenc` Worker (M3-B — NVENC Hardware Video Encode)

隔離式硬體影音轉碼 Worker，使用 `LocalGPU-OS` 獨立的 `ResourceClass.GPU_ENCODE` 資源類別（與 `GPU_COMPUTE` 解耦），透過本機 `ffmpeg` 調用 NVIDIA NVENC (`h264_nvenc` / `hevc_nvenc` / `av1_nvenc`)，並支援無 GPU 時降級為 `libx264` / `libx265` / `libsvtav1`。

## 安裝隔離虛擬環境

```powershell
python -m venv workers/video_nvenc/.venv
```

## 使用範例

```powershell
$env:PYTHONPATH="src"
python -m localgpu_os.presentation.cli run video_nvenc `
  --input-manifest .\inputs\videos_manifest.json `
  --allowed-root .\inputs `
  --allow-cpu-fallback `
  --json `
  -- --output-dir .\output\nvenc_001 --codec hevc --preset p4 --cq 24
```

詳細規格見 [docs/M3-B_VIDEO_NVENC_WORKER_SPEC.md](../../docs/M3-B_VIDEO_NVENC_WORKER_SPEC.md)。
