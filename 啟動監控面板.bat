@echo off
cd /d "%~dp0"
echo ============================================================
echo   LocalGPU-OS 本機即時監控面板啟動器 (127.0.0.1:8765)
echo   瀏覽器將自動開啟並完成連線；關閉本視窗即停止監控服務。
echo ============================================================
echo.
where lgpu >nul 2>nul
if %errorlevel%==0 (
    lgpu dashboard --port 8765 --allowed-root "%~dp0." --workers-dir "%~dp0workers" --state-dir "%~dp0.localgpu_os"
) else (
    set "PYTHONPATH=%~dp0src"
    python -m localgpu_os.presentation.cli dashboard --port 8765 --allowed-root "%~dp0." --workers-dir "%~dp0workers" --state-dir "%~dp0.localgpu_os"
)
pause
