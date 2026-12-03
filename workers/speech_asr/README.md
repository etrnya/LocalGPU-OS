# 🎙️ `speech_asr` Worker (M3-C — Offline Speech ASR)

隔離式離線語音轉錄 Worker，透過本機 `ffmpeg` 統一解碼為 16kHz mono PCM WAV（完全繞過 PyAV 相容性問題），搭配 `faster-whisper`（`local_files_only=True` 嚴守 `RUNTIME_OFFLINE`，支援 CUDA `float16` / CPU `int8` 與 Windows CUDA DLL 自動註冊），原子產出 `transcript.json`、`transcript.srt`、`transcript.md` 與 `metadata.json`。

## 安裝隔離虛擬環境

```powershell
python -m venv workers/speech_asr/.venv
# 生產環境安裝 faster-whisper 與 CUDA 12 DLL（選配）：
# workers/speech_asr/.venv/Scripts/python.exe -m pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12
```

## 使用範例

```powershell
$env:PYTHONPATH="src"
python -m localgpu_os.presentation.cli run speech_asr `
  --input-manifest .\inputs\audio_manifest.json `
  --allowed-root .\inputs `
  --allow-cpu-fallback `
  --json `
  -- --output-dir .\output\asr_001 --job-id asr_001 --model-size large-v3-turbo --language zh
```

詳細規格見 [docs/M3-C_SPEECH_ASR_WORKER_SPEC.md](../../docs/M3-C_SPEECH_ASR_WORKER_SPEC.md)。
