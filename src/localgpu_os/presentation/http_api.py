"""Presentation-layer Local Secure HTTP API Server (M2-C, zero external dependencies).

Security controls (Fail-Closed):
- Strictly loopback-only bind (127.0.0.1 or ::1)
- Host header allowlist (blocks DNS rebinding)
- High-entropy Bearer Token authentication (constant-time hmac.compare_digest)
- Explicit Origin allowlist (no wildcard '*', blocks unauthorized browser/CSRF requests)
- Strict Content-Type and Request Body size enforcement
- Defensive response headers (nosniff, no-store, DENY framing)
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json
import secrets
import threading
from typing import Any
from urllib.parse import urlparse

from localgpu_os.application.api_service import (
    ApiBadRequestError,
    ApiServiceError,
    LocalApiService,
)


ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1", "::1"})
MIN_TOKEN_LENGTH = 16
DASHBOARD_CSP = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'"
)
_DASHBOARD_HTML_CACHE: bytes | None = None


def load_dashboard_html() -> bytes:
    """Load packaged single-file local Web Dashboard HTML without external dependencies."""
    global _DASHBOARD_HTML_CACHE
    if _DASHBOARD_HTML_CACHE is None:
        _DASHBOARD_HTML_CACHE = (
            resources.files("localgpu_os.presentation")
            .joinpath("dashboard.html")
            .read_bytes()
        )
    return _DASHBOARD_HTML_CACHE


@dataclass(frozen=True)
class LocalHttpApiConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    bearer_token: str | None = None
    allowed_origins: tuple[str, ...] = ()
    max_body_bytes: int = 1024 * 1024  # 1 MiB

    def __post_init__(self) -> None:
        if self.host not in ALLOWED_BIND_HOSTS:
            raise ValueError(
                f"Refusing non-loopback bind host {self.host!r}; "
                f"only {sorted(ALLOWED_BIND_HOSTS)} are permitted."
            )
        if not isinstance(self.port, int) or isinstance(self.port, bool) or self.port < 0 or self.port > 65535:
            raise ValueError(f"Invalid port: {self.port!r}")
        if self.bearer_token is not None:
            if (
                not isinstance(self.bearer_token, str)
                or len(self.bearer_token) < MIN_TOKEN_LENGTH
                or any(ch.isspace() for ch in self.bearer_token)
            ):
                raise ValueError(
                    f"Bearer token must be at least {MIN_TOKEN_LENGTH} non-whitespace characters."
                )
        for origin in self.allowed_origins:
            if not isinstance(origin, str) or origin.strip() == "*" or not origin.startswith(("http://", "https://")):
                raise ValueError(
                    f"Invalid allowed origin {origin!r}; wildcard '*' is forbidden and scheme must be http/https."
                )
        if self.max_body_bytes < 1024 or self.max_body_bytes > 16 * 1024 * 1024:
            raise ValueError("max_body_bytes must be between 1024 and 16 MiB.")


def _parse_host_header(host_header: str) -> str:
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return ""
        return raw[: end + 1]
    if ":" in raw:
        return raw.split(":", 1)[0]
    return raw


class _LocalGpuThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        api_service: LocalApiService,
        api_token: str,
        allowed_origins: frozenset[str],
        max_body_bytes: int,
    ) -> None:
        self.api_service = api_service
        self.api_token = api_token
        self.allowed_origins = allowed_origins
        self.max_body_bytes = max_body_bytes
        super().__init__(server_address, handler_cls)


class _LocalGpuApiHandler(BaseHTTPRequestHandler):
    server: _LocalGpuThreadingHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Never log Authorization tokens or noisy stderr lines during library/test usage
        return

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        cors_origin: str | None = None,
    ) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        if cors_origin is not None:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", DASHBOARD_CSP)
        self.end_headers()
        self.wfile.write(body)

    def _check_host_and_origin(self) -> tuple[bool, str | None]:
        host_hdr = self.headers.get("Host", "")
        hostname = _parse_host_header(host_hdr)
        if hostname not in ("127.0.0.1", "localhost", "[::1]"):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "FORBIDDEN_HOST", "message": "Non-loopback Host header rejected."},
            )
            return False, None

        origin = self.headers.get("Origin")
        if origin is not None:
            same_origin = f"http://{host_hdr.strip()}"
            if origin == same_origin:
                return True, None
            if origin not in self.server.allowed_origins:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "FORBIDDEN_ORIGIN", "message": "Origin not in allowlist."},
                )
                return False, None
            return True, origin
        return True, None

    def _check_bearer_auth(self, cors_origin: str | None) -> bool:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "UNAUTHORIZED", "message": "Missing or malformed Bearer token."},
                cors_origin=cors_origin,
            )
            return False
        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided.encode("utf-8"), self.server.api_token.encode("utf-8")):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "UNAUTHORIZED", "message": "Invalid Bearer token."},
                cors_origin=cors_origin,
            )
            return False
        return True

    def _read_json_body(self, cors_origin: str | None) -> dict[str, Any] | None:
        ctype = self.headers.get("Content-Type", "")
        media_type = ctype.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            self._send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "UNSUPPORTED_MEDIA_TYPE", "message": "Content-Type must be application/json."},
                cors_origin=cors_origin,
            )
            return None

        length_raw = self.headers.get("Content-Length")
        if length_raw is None:
            self._send_json(
                HTTPStatus.LENGTH_REQUIRED,
                {"error": "LENGTH_REQUIRED", "message": "Content-Length header is required."},
                cors_origin=cors_origin,
            )
            return None
        try:
            content_length = int(length_raw)
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_CONTENT_LENGTH", "message": "Invalid Content-Length header."},
                cors_origin=cors_origin,
            )
            return None
        if content_length < 0 or content_length > self.server.max_body_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {
                    "error": "PAYLOAD_TOO_LARGE",
                    "message": f"Request body exceeds limit ({self.server.max_body_bytes} bytes).",
                },
                cors_origin=cors_origin,
            )
            return None

        raw_bytes = self.rfile.read(content_length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_JSON", "message": f"Malformed JSON body: {exc}"},
                cors_origin=cors_origin,
            )
            return None
        if not isinstance(parsed, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_JSON", "message": "JSON body must be an object."},
                cors_origin=cors_origin,
            )
            return None
        return parsed

    def do_OPTIONS(self) -> None:  # noqa: N802
        ok, cors_origin = self._check_host_and_origin()
        if not ok:
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Content-Length", "0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if cors_origin is not None:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        ok, cors_origin = self._check_host_and_origin()
        if not ok:
            return

        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/", "/dashboard"):
            self._send_html(HTTPStatus.OK, load_dashboard_html())
            return

        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "service": "localgpu-os"},
                cors_origin=cors_origin,
            )
            return

        if not self._check_bearer_auth(cors_origin):
            return

        try:
            if path == "/api/v1/doctor":
                self._send_json(HTTPStatus.OK, self.server.api_service.doctor(), cors_origin=cors_origin)
                return
            if path == "/api/v1/status":
                self._send_json(HTTPStatus.OK, self.server.api_service.status(), cors_origin=cors_origin)
                return
            if path == "/api/v1/workers":
                self._send_json(HTTPStatus.OK, self.server.api_service.list_workers(), cors_origin=cors_origin)
                return
            if path == "/api/v1/runs":
                self._send_json(HTTPStatus.OK, self.server.api_service.list_runs(), cors_origin=cors_origin)
                return
            if path.startswith("/api/v1/runs/"):
                run_id = path[len("/api/v1/runs/") :]
                if "/" not in run_id and run_id:
                    self._send_json(
                        HTTPStatus.OK,
                        self.server.api_service.get_run(run_id),
                        cors_origin=cors_origin,
                    )
                    return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "NOT_FOUND", "message": f"Unknown endpoint: {path}"},
                cors_origin=cors_origin,
            )
        except ApiServiceError as exc:
            self._send_json(
                exc.status_code,
                {"error": exc.code, "message": exc.message},
                cors_origin=cors_origin,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"},
                cors_origin=cors_origin,
            )

    def do_POST(self) -> None:  # noqa: N802
        ok, cors_origin = self._check_host_and_origin()
        if not ok:
            return
        if not self._check_bearer_auth(cors_origin):
            return

        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/api/v1/runs":
                body = self._read_json_body(cors_origin)
                if body is None:
                    return
                record = self.server.api_service.submit_run(body)
                self._send_json(HTTPStatus.ACCEPTED, record, cors_origin=cors_origin)
                return

            if path.startswith("/api/v1/runs/") and path.endswith("/cancel"):
                run_id = path[len("/api/v1/runs/") : -len("/cancel")]
                if "/" not in run_id and run_id:
                    record = self.server.api_service.cancel_run(run_id)
                    self._send_json(HTTPStatus.ACCEPTED, record, cors_origin=cors_origin)
                    return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "NOT_FOUND", "message": f"Unknown endpoint: {path}"},
                cors_origin=cors_origin,
            )
        except ApiBadRequestError as exc:
            self._send_json(
                exc.status_code,
                {"error": exc.code, "message": exc.message},
                cors_origin=cors_origin,
            )
        except ApiServiceError as exc:
            self._send_json(
                exc.status_code,
                {"error": exc.code, "message": exc.message},
                cors_origin=cors_origin,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"},
                cors_origin=cors_origin,
            )


class LocalHttpApiServer:
    """Managed lifecycle wrapper around ThreadingHTTPServer for LocalGPU-OS."""

    def __init__(
        self,
        api_service: LocalApiService,
        config: LocalHttpApiConfig | None = None,
    ) -> None:
        self._config = config or LocalHttpApiConfig()
        self._token = self._config.bearer_token or secrets.token_urlsafe(32)
        self._httpd = _LocalGpuThreadingHTTPServer(
            (self._config.host, self._config.port),
            _LocalGpuApiHandler,
            api_service=api_service,
            api_token=self._token,
            allowed_origins=frozenset(self._config.allowed_origins),
            max_body_bytes=self._config.max_body_bytes,
        )
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._config.host

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host_fmt = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host_fmt}:{self.port}"

    @property
    def bearer_token(self) -> str:
        return self._token

    def serve_forever(self) -> None:
        self._httpd.serve_forever(poll_interval=0.25)

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="lgpu-http-api",
            daemon=True,
        )
        self._thread.start()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> LocalHttpApiServer:
        self.start_background()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
