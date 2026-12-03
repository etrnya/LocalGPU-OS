# 🛠️ M2-C Engineering Design & Test Specification: Local Secure HTTP API (`lgpu serve`)

> **階段編號**：`M2-C`（獨立開發分支 `feat/m2c-local-http-api`，保留已封存基線 `m2-b-embedding-worker-v1.0.0` 不動）  
> **目標模組**：`src/localgpu_os/application/api_service.py`、`src/localgpu_os/presentation/http_api.py`、`src/localgpu_os/presentation/cli.py`  
> **核心定位**：提供**零外部框架依賴**（純 Python 3.10+ 標準庫 `ThreadingHTTPServer`）的本機安全 HTTP API，讓 Node.js（如 `model-hub-agent`）與瀏覽器端（如 `ZeroRAG`）在嚴格防禦下安全呼叫 `LocalGPU-OS` 資源仲裁與隔離 Workers。

---

## 1. 安全邊界與 Fail-Closed 不變量 (Security Invariants)

1. **強制回環綁定 (Loopback-Only Bind)**：
   - 僅允許綁定 `127.0.0.1` 或 `::1`；任何外部介面（如 `0.0.0.0`、LAN IP）於初始化時直接拋出 `ValueError` 拒絕啟動。
2. **DNS Rebinding 防護 (`Host` Header Allowlist)**：
   - 所有請求必須攜帶合法回環 `Host` 標頭（`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`）；其餘一律回傳 `403 Forbidden`。
3. **高熵 Bearer Token 認證**：
   - 除 `GET /health` 僅回最小存活狀態 `{"status": "ok", "service": "localgpu-os"}` 外，所有 `/api/v1/*` 端點一律要求 `Authorization: Bearer <token>`。
   - 使用常數時間 `hmac.compare_digest` 比對；未指定時自動以 `secrets.token_urlsafe(32)` 生成；拒絕長度小於 16 字元之弱 Token。
4. **Origin / CSRF 白名單**：
   - 若請求帶有 `Origin` 標頭，僅當精確匹配 `--allow-origin` 白名單時才放行並回傳 `Access-Control-Allow-Origin: <origin>` + `Vary: Origin`；未授權 Origin 一律回傳 `403 Forbidden`。絕不輸出 `*`。
   - 所有 `POST` 狀態變更端點須攜帶 `Content-Type: application/json`（除無 Body 之 `/cancel`），搭配 Bearer Token 阻斷跨站表單 CSRF。
5. **輸入路徑、Worker 與參數白名單**：
   - `POST /api/v1/runs` 僅放行 `allowed_workers` 白名單內之 Worker，輸入檔案強制受 `allowed_root` 限制（由 Core OS `validate_json_file_manifest()` 阻斷 `../` 與 Symlink 逃逸）。
   - `extra_args` 採嚴格旗標白名單（僅允許安全無害的推論選項如 `--batch-size`, `--max-length`, `--split-paragraphs`, `--dpi`, `--export-review-images`, `--review-dpi`, `--strict-backend`），**禁止呼叫端覆寫 `--output-dir` 或 `--model-dir`**；輸出目錄一律由伺服端受控分配於 `<output_root>/<run_id>`。
6. **資源上限與安全回應標頭**：
   - Request Body 預設上限 `1 MiB`（超限回 `413 Payload Too Large`）。
   - 所有回應附加 `X-Content-Type-Options: nosniff`、`Cache-Control: no-store`、`X-Frame-Options: DENY`。

---

## 2. REST API 端點契約

| Method & Path | 認證 | 說明 | 成功狀態碼 |
| :--- | :---: | :--- | :---: |
| `GET /health` | 免 | 最小存活探測（不洩漏硬體或本機路徑） | `200 OK` |
| `GET /api/v1/doctor` | Bearer | 執行 `DoctorService` 硬體與動態策略健檢 | `200 OK` |
| `GET /api/v1/status` | Bearer | 查詢即時 `VramGate` 狀態、可用 VRAM 與活躍租約 | `200 OK` |
| `GET /api/v1/workers` | Bearer | 列出白名單內已註冊 Worker Manifest 與 `.venv` 安裝狀態 | `200 OK` |
| `POST /api/v1/runs` | Bearer | 非同步提交 Worker 任務，回傳 `run_id` | `202 Accepted` |
| `GET /api/v1/runs/<run_id>` | Bearer | 查詢任務狀態（`QUEUED` / `RUNNING` / `SUCCEEDED` / `FAILED` / `CANCELLED`）與結果 | `200 OK` |
| `POST /api/v1/runs/<run_id>/cancel` | Bearer | 觸發 7 步驟跨平台優雅取消協議 | `202 Accepted` |

---

## 3. 測試與驗收矩陣 (`tests/test_m2c_local_http_api.py`)

| 測試編號 | 測試情境 | 驗證重點 |
| :---: | :--- | :--- |
| **`H1`** | 非回環綁定與弱 Token 拒絕 | `0.0.0.0` / LAN IP 與短 Token 於初始化時 Fail-Closed 拋出 `ValueError`。 |
| **`H2`** | Bearer Token 認證與唯讀端點 | `/health` 免 Token；缺/錯 Token 回 `401`；正確 Token 正常回傳 `doctor`、`status`、`workers`。 |
| **`H3`** | `Host` DNS Rebinding 與 `Origin` 白名單 | 偽造 `Host` 回 `403`；未授權 `Origin` 回 `403`；授權 `Origin` 正常通過 `OPTIONS` 與 `GET` 並帶 `Vary: Origin`。 |
| **`H4`** | 濫用防禦（Body 上限、Worker 白名單、參數注入、路徑穿越） | 超大 Body 回 `413`、非 JSON `Content-Type` 回 `415`、未授權 Worker 回 `403`、注入 `--output-dir` 回 `400`、`../` 路徑穿越被拒絕。 |
| **`H5`** | 端對端非同步執行 Worker (`POST /runs` → `GET /runs/<id>`) | 成功透過 HTTP 提交並輪詢完成隔離 Worker，取得合法結構化輸出。 |
| **`H6`** | 端對端優雅取消 (`POST /runs/<id>/cancel`) | 執行中途觸發 HTTP cancel，確認走完 7 步驟取消協議並轉為 `CANCELLED`。 |
