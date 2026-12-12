from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import secrets
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from runners import BotManager, is_docker_available


STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "stad_console_session"
SESSION_TTL_SEC = 86400
LOGIN_WINDOW_SEC = 60
LOGIN_MAX_FAILURES = 5

LOGIN_HTML = b"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Stad Gamethon Console - Sign In</title>
  <style>
    * { box-sizing: border-box; }
    body { margin:0; min-height:100vh; display:grid; place-items:center; background:#0b0f14; color:#e6edf3; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
    .card { width:100%; max-width:360px; background:#161c24; border:1px solid #262f3b; border-radius:10px; padding:24px; box-shadow:0 20px 50px rgba(0,0,0,0.45); }
    h1 { margin:0 0 6px; font-size:18px; font-weight:700; }
    p { margin:0 0 18px; font-size:12px; color:#8b949e; }
    label { display:block; font-size:12px; color:#cbd5e1; margin-bottom:5px; }
    input { width:100%; padding:9px 11px; margin-bottom:14px; background:#0e1319; border:1px solid #262f3b; border-radius:6px; color:#e6edf3; font-size:13px; }
    input:focus { outline:none; border-color:#3b82f6; }
    button { width:100%; padding:10px; background:#2563eb; border:0; border-radius:6px; color:#fff; font-size:13px; font-weight:600; cursor:pointer; }
    button:hover { background:#1d4ed8; }
    .err { display:none; margin-top:12px; padding:8px 10px; border-radius:6px; background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.4); color:#fca5a5; font-size:12px; }
  </style>
</head>
<body>
  <form class="card" id="loginForm">
    <h1>Stad Gamethon Console</h1>
    <p>Authentication required to access console and controls.</p>
    <label for="u">Username</label>
    <input id="u" name="username" autocomplete="username" required autofocus />
    <label for="p">Password</label>
    <input id="p" name="password" type="password" autocomplete="current-password" required />
    <button type="submit">Sign In</button>
    <div class="err" id="errBox">Invalid username or password</div>
  </form>
  <script>
    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = document.getElementById("errBox");
      errBox.style.display = "none";
      const res = await fetch("/api/login", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          username: document.getElementById("u").value,
          password: document.getElementById("p").value
        })
      });
      if (res.ok) { location.replace("/"); }
      else {
        errBox.textContent = res.status === 429 ? "Too many attempts. Try again in a minute." : "Invalid username or password";
        errBox.style.display = "block";
      }
    });
  </script>
</body>
</html>"""


def make_handler(
    manager: BotManager,
    *,
    auth_enabled: bool = True,
    auth_user: str | None = None,
    auth_pass: str | None = None,
    cookie_secure: bool | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Создаёт HTTP-обработчик, привязанный к экземпляру BotManager и серверной авторизации."""
    expected_user = (auth_user if auth_user is not None else os.environ.get("CONSOLE_AUTH_USER", "admin")).strip() or "admin"
    expected_pass = auth_pass if auth_pass is not None else os.environ.get("CONSOLE_AUTH_PASS", "")
    if auth_enabled and (not expected_pass.strip() or expected_pass == "change-me-now"):
        raise ValueError("Set CONSOLE_AUTH_PASS to a private password before starting the console")
    if cookie_secure is None:
        cookie_secure = os.environ.get("CONSOLE_AUTH_COOKIE_SECURE", "0") == "1"
    cookie_flags = "; HttpOnly; SameSite=Strict; Path=/" + ("; Secure" if cookie_secure else "")
    # Stable across restarts so already running schedulers can reconnect.
    service_token = (
        hmac.new(expected_pass.encode("utf-8"), b"stad-console-scheduler-v1", "sha256").hexdigest()
        if auth_enabled else ""
    )
    manager.console_api_token = service_token

    sessions: dict[str, float] = {}
    login_failures: dict[str, list[float]] = {}
    sessions_lock = threading.Lock()

    class ConsoleHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def end_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "same-origin")
            super().end_headers()

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if status >= 400:
                # Rejected requests may still have an unread body.
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, html_bytes: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def _is_authenticated(self) -> bool:
            if not auth_enabled:
                return True
            if urlparse(self.path).path.startswith("/api/"):
                supplied = self.headers.get("Authorization", "")
                if hmac.compare_digest(supplied.encode("utf-8"), f"Bearer {service_token}".encode("utf-8")):
                    return True
            token = self._session_token()
            now = time.monotonic()
            with sessions_lock:
                exp = sessions.get(token)
                if exp is None or exp <= now:
                    sessions.pop(token, None)
                    return False
                return True

        def _session_token(self) -> str:
            raw_cookie = self.headers.get("Cookie", "")
            if not raw_cookie:
                return ""
            cookie: SimpleCookie[str] = SimpleCookie()
            try:
                cookie.load(raw_cookie)
            except Exception:
                return ""
            morsel = cookie.get(SESSION_COOKIE)
            return morsel.value if morsel else ""

        def _require_same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            foreign = self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site"
            if origin:
                parsed_origin = urlparse(origin)
                foreign = foreign or (
                    parsed_origin.scheme not in ("http", "https")
                    or parsed_origin.netloc.lower() != self.headers.get("Host", "").lower()
                )
            if foreign:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                return False
            return True

        def _require_auth_api(self) -> bool:
            if self._is_authenticated():
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            return False

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._is_authenticated():
                if path.startswith("/api/"):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                else:
                    self._send_html(HTTPStatus.UNAUTHORIZED, LOGIN_HTML)
                return

            qs = parse_qs(parsed.query)
            world_id = qs.get("world_id", [None])[0]
            team_id = qs.get("team_id", [None])[0]

            if path == "/" or path == "/index.html":
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI not found"})
                    return
                self._send_html(HTTPStatus.OK, index_file.read_bytes())
                return

            if path == "/api/meta":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "docker_available": is_docker_available(),
                        "db_path": str(manager.storage.db_path),
                    },
                )
                return

            if path == "/api/worlds":
                self._send_json(HTTPStatus.OK, {"worlds": manager.list_worlds()})
                return

            if path == "/api/teams":
                self._send_json(HTTPStatus.OK, {"teams": manager.list_teams(world_id)})
                return

            if path == "/api/hosts":
                self._send_json(HTTPStatus.OK, {"hosts": manager.list_hosts(world_id, team_id)})
                return

            if path == "/api/images":
                self._send_json(HTTPStatus.OK, {"images": manager.list_images(world_id, team_id)})
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 3 and parts[0] == "proxy" and parts[1] == "dashboard":
                image_id = parts[2]
                sub_path = "/" + "/".join(parts[3:])
                if path.endswith("/") and not sub_path.endswith("/"):
                    sub_path += "/"
                if parsed.query:
                    sub_path += f"?{parsed.query}"
                try:
                    target_host, target_port = manager.get_dashboard_target(image_id)
                    conn = http.client.HTTPConnection(target_host, target_port, timeout=15.0)
                    conn.request("GET", sub_path)
                    resp = conn.getresponse()
                    disposition = resp.getheader("Content-Disposition")
                    if disposition and disposition.lower().startswith("attachment"):
                        try:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", resp.getheader("Content-Type") or "application/octet-stream")
                            self.send_header("Content-Disposition", disposition)
                            length = resp.getheader("Content-Length")
                            if length is not None:
                                self.send_header("Content-Length", length)
                            else:
                                self.send_header("Connection", "close")
                                self.close_connection = True
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            while chunk := resp.read(65536):
                                self.wfile.write(chunk)
                        except (OSError, http.client.HTTPException):
                            self.close_connection = True
                        finally:
                            conn.close()
                        return
                    data = resp.read()
                    ctype = resp.getheader("Content-Type") or "application/octet-stream"
                    conn.close()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValueError, RuntimeError) as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if len(parts) == 4 and parts[0] == "api" and parts[1] == "images" and parts[3] == "logs":
                image_id = parts[2]
                tail = int(qs.get("tail", ["200"])[0])
                try:
                    lines = manager.get_logs(image_id, tail=tail)
                    self._send_json(HTTPStatus.OK, {"id": image_id, "lines": lines})
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._require_same_origin():
                return
            path = urlparse(self.path).path
            if path == "/api/login":
                now = time.monotonic()
                ip = self.client_address[0]
                # Prune both maps; reserve an attempt before reading credentials.
                with sessions_lock:
                    for key, expiry in list(sessions.items()):
                        if expiry <= now:
                            del sessions[key]
                    for key, attempts in list(login_failures.items()):
                        recent = [t for t in attempts if t > now - LOGIN_WINDOW_SEC]
                        if recent:
                            login_failures[key] = recent
                        else:
                            del login_failures[key]
                    attempts = login_failures.setdefault(ip, [])
                    limited = len(attempts) >= LOGIN_MAX_FAILURES
                    if not limited:
                        attempts.append(now)
                if limited:
                    self.send_response(HTTPStatus.TOO_MANY_REQUESTS)
                    self.send_header("Retry-After", str(LOGIN_WINDOW_SEC))
                    self.send_header("Content-Length", "0")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    return
                try:
                    if int(self.headers.get("Content-Length", "0")) > 4096:
                        raise ValueError("Login body too large")
                    data = self._read_json_body()
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                    return
                user = str(data.get("username", ""))
                pw = str(data.get("password", ""))
                user_ok = hmac.compare_digest(user.encode("utf-8"), expected_user.encode("utf-8"))
                pass_ok = hmac.compare_digest(pw.encode("utf-8"), expected_pass.encode("utf-8"))
                if auth_enabled and user_ok and pass_ok:
                    token = secrets.token_urlsafe(32)
                    with sessions_lock:
                        sessions[token] = time.monotonic() + SESSION_TTL_SEC
                        login_failures.pop(ip, None)
                        sessions.pop(self._session_token(), None)
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header(
                        "Set-Cookie",
                        f"{SESSION_COOKIE}={token}{cookie_flags}; Max-Age={SESSION_TTL_SEC}",
                    )
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid credentials"})
                return

            if path == "/api/logout":
                with sessions_lock:
                    sessions.pop(self._session_token(), None)
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Set-Cookie", f"{SESSION_COOKIE}={cookie_flags}; Max-Age=0")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(body)
                return

            if not self._require_auth_api():
                return

            parts = [p for p in path.split("/") if p]

            try:
                if path == "/api/worlds":
                    w = manager.create_world(self._read_json_body())
                    self._send_json(HTTPStatus.CREATED, {"world": w})
                    return

                if path == "/api/teams":
                    t = manager.create_team(self._read_json_body())
                    self._send_json(HTTPStatus.CREATED, {"team": t})
                    return

                if path == "/api/hosts":
                    h = manager.create_host(self._read_json_body())
                    self._send_json(HTTPStatus.CREATED, {"host": h})
                    return

                if path == "/api/images":
                    img = manager.create_image(self._read_json_body())
                    self._send_json(HTTPStatus.CREATED, {"image": img})
                    return

                if len(parts) == 4 and parts[0] == "api" and parts[1] == "images":
                    image_id, action = parts[2], parts[3]
                    if action == "start":
                        body = self._read_json_body()
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "image": manager.start_image(
                                    image_id,
                                    round_id=body.get("round_id"),
                                    log_file=body.get("log_file"),
                                )
                            },
                        )
                        return
                    if action == "stop":
                        self._send_json(HTTPStatus.OK, {"image": manager.stop_image(image_id)})
                        return
                    if action == "restart":
                        self._send_json(HTTPStatus.OK, {"image": manager.restart_image(image_id)})
                        return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_PATCH(self) -> None:  # noqa: N802
            if not self._require_same_origin():
                return
            if not self._require_auth_api():
                return
            path = urlparse(self.path).path
            parts = [p for p in path.split("/") if p]
            if len(parts) != 3 or parts[0] != "api":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            resource, item_id = parts[1], parts[2]
            try:
                payload = self._read_json_body()
                if resource == "worlds":
                    self._send_json(HTTPStatus.OK, {"world": manager.update_world(item_id, payload)})
                    return
                if resource == "teams":
                    self._send_json(HTTPStatus.OK, {"team": manager.update_team(item_id, payload)})
                    return
                if resource == "hosts":
                    self._send_json(HTTPStatus.OK, {"host": manager.update_host(item_id, payload)})
                    return
                if resource == "images":
                    self._send_json(HTTPStatus.OK, {"image": manager.update_image(item_id, payload)})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._require_same_origin():
                return
            if not self._require_auth_api():
                return
            path = urlparse(self.path).path
            parts = [p for p in path.split("/") if p]
            if len(parts) != 3 or parts[0] != "api":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            resource, item_id = parts[1], parts[2]
            try:
                if resource == "worlds":
                    manager.delete_world(item_id)
                elif resource == "teams":
                    manager.delete_team(item_id)
                elif resource == "hosts":
                    manager.delete_host(item_id)
                elif resource == "images":
                    manager.delete_image(item_id)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": item_id})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})

    return ConsoleHandler


def create_server(
    host: str, port: int, root_dir: Path, db_path: Path | None = None
) -> tuple[ThreadingHTTPServer, BotManager]:
    manager = BotManager(root_dir=root_dir, db_path=db_path)
    server = ThreadingHTTPServer((host, port), make_handler(manager))
    return server, manager


def main() -> None:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="DatsEscape Bot Control Console")
    parser.add_argument("--host", default=os.environ.get("BOT_CONSOLE_BIND", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BOT_CONSOLE_PORT", "8090")))
    parser.add_argument("--root-dir", default=str(default_root))
    parser.add_argument("--db-path", default=os.environ.get("BOT_CONSOLE_DB_FILE", ""))
    args = parser.parse_args()

    db_path = Path(args.db_path) if args.db_path else None
    server, manager = create_server(args.host, args.port, Path(args.root_dir), db_path)

    def _shutdown(*_: Any) -> None:
        manager.shutdown_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(
        f"Bot Console listening on http://{args.host}:{args.port} "
        f"(root={args.root_dir}, db={manager.storage.db_path})"
    )
    try:
        server.serve_forever()
    finally:
        manager.shutdown_all()


if __name__ == "__main__":
    main()
