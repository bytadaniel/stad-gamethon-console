from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from runners import BotManager, is_docker_available


STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_handler(manager: BotManager) -> type[BaseHTTPRequestHandler]:
    """Создаёт HTTP-обработчик, привязанный к экземпляру BotManager."""

    class ConsoleHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, html_bytes: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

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
            path = urlparse(self.path).path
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
