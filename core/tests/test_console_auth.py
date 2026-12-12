from __future__ import annotations

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))

import console_app  # noqa: E402
from runners import BotManager, ImageRuntime  # noqa: E402


class ConsoleAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = mock.Mock()
        self.manager.list_worlds.return_value = []
        self.manager.list_images.return_value = []
        self.handler = console_app.make_handler(
            self.manager, auth_user="admin", auth_pass="private-password"
        )

    def request(self, method, path, body=None, headers=None, handler=None):
        raw_body = json.dumps(body).encode() if body is not None else b""
        request_headers = {
            "Host": "localhost",
            "Content-Type": "application/json",
            "Content-Length": str(len(raw_body)),
            "Connection": "close",
            **(headers or {}),
        }
        raw = (
            f"{method} {path} HTTP/1.1\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in request_headers.items())
            + "\r\n"
        ).encode() + raw_body
        class MemorySocket:
            def __init__(self):
                self.response = bytearray()

            def makefile(self, *args):
                return io.BytesIO(raw)

            def sendall(self, data):
                self.response.extend(data)

        connection = MemorySocket()
        (handler or self.handler)(connection, ("127.0.0.1", 1234), None)
        head, _, payload = bytes(connection.response).partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        response_headers = dict(line.split(": ", 1) for line in lines[1:])
        return int(lines[0].split()[1]), response_headers, payload

    def login(self, **kwargs):
        status, headers, _ = self.request(
            "POST", "/api/login",
            kwargs.pop("body", {"username": "admin", "password": "private-password"}),
            **kwargs,
        )
        self.assertEqual(status, 200)
        return headers["Set-Cookie"].split(";", 1)[0]

    def test_all_protected_routes_reject_before_manager(self):
        routes = [("GET", "/"), ("GET", "/index.html"),
                  ("GET", "/proxy/dashboard/id/"), ("GET", "/api/meta"),
                  ("GET", "/api/images/id/logs")]
        for resource in ("worlds", "teams", "hosts", "images"):
            routes.extend([
                ("GET", f"/api/{resource}"), ("POST", f"/api/{resource}"),
                ("PATCH", f"/api/{resource}/id"), ("DELETE", f"/api/{resource}/id"),
            ])
        for action in ("start", "stop", "restart"):
            routes.append(("POST", f"/api/images/id/{action}"))
        for method, path in routes:
            with self.subTest(method=method, path=path):
                status, _, _ = self.request(method, path, {"name": "intruder"})
                self.assertEqual(status, 401)
        self.assertEqual(self.manager.mock_calls, [])

    def test_login_cookie_logout_and_revocation(self):
        cookie = self.login()
        status, headers, _ = self.request("GET", "/api/worlds", headers={"Cookie": cookie})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Frame-Options"], "SAMEORIGIN")
        self.assertEqual(self.request("GET", "/", headers={"Cookie": cookie})[0], 200)
        status, headers, _ = self.request("POST", "/api/logout", headers={"Cookie": cookie})
        self.assertEqual(status, 200)
        self.assertIn("Max-Age=0", headers["Set-Cookie"])
        self.assertEqual(self.request("DELETE", "/api/worlds/id", headers={"Cookie": cookie})[0], 401)
        self.manager.delete_world.assert_not_called()

    def test_cookie_flags_unicode_and_forgery(self):
        handler = console_app.make_handler(
            self.manager, auth_user="оператор", auth_pass="сложный-пароль", cookie_secure=True
        )
        status, headers, _ = self.request(
            "POST", "/api/login", {"username": "оператор", "password": "сложный-пароль"}, handler=handler
        )
        self.assertEqual(status, 200)
        for flag in ("HttpOnly", "SameSite=Strict", "Path=/", "Secure", "Max-Age=86400"):
            self.assertIn(flag, headers["Set-Cookie"])
        self.assertNotIn("сложный", headers["Set-Cookie"])
        for cookie in ("stad_console_session=forged", 'stad_console_session="unterminated'):
            self.assertEqual(self.request("GET", "/api/images", headers={"Cookie": cookie})[0], 401)

    def test_expired_and_previous_login_sessions_rejected(self):
        with mock.patch("console_app.time.monotonic", return_value=100):
            cookie = self.login()
            replacement = self.login(headers={"Cookie": cookie})
            self.assertEqual(self.request("GET", "/api/worlds", headers={"Cookie": cookie})[0], 401)
        with mock.patch("console_app.time.monotonic", return_value=100 + console_app.SESSION_TTL_SEC):
            self.assertEqual(self.request("GET", "/api/worlds", headers={"Cookie": replacement})[0], 401)

    def test_missing_and_placeholder_password_fail_closed(self):
        for password in ("", "  ", "change-me-now"):
            with self.subTest(password=password), self.assertRaisesRegex(ValueError, "CONSOLE_AUTH_PASS"):
                console_app.make_handler(self.manager, auth_pass=password)

    def test_login_throttle_and_recovery(self):
        with mock.patch("console_app.time.monotonic", return_value=100):
            for _ in range(console_app.LOGIN_MAX_FAILURES):
                self.assertEqual(self.request("POST", "/api/login", {"password": "wrong"})[0], 401)
            status, headers, _ = self.request("POST", "/api/login", {})
            self.assertEqual(status, 429)
            self.assertEqual(headers["Retry-After"], "60")
        with mock.patch("console_app.time.monotonic", return_value=161):
            self.login()

    def test_cross_origin_writes_and_logout_rejected(self):
        cookie = self.login()
        for method, path in (("POST", "/api/login"), ("POST", "/api/logout"),
                             ("POST", "/api/teams"), ("PATCH", "/api/worlds/id"),
                             ("DELETE", "/api/worlds/id")):
            for foreign in ({"Origin": "https://evil.example"}, {"Origin": "null"},
                            {"Sec-Fetch-Site": "cross-site"},
                            {"Origin": "http://localhost.evil.example"}):
                with self.subTest(method=method, path=path, headers=foreign):
                    status, _, _ = self.request(method, path, {}, {"Cookie": cookie, **foreign})
                    self.assertEqual(status, 403)
        self.assertEqual(self.request("GET", "/api/worlds", headers={"Cookie": cookie})[0], 200)
        self.manager.delete_world.assert_not_called()
        self.manager.create_team.assert_not_called()

    def test_authenticated_crud_and_scheduler_api(self):
        cookie = self.login()
        headers = {"Cookie": cookie, "Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}
        self.assertEqual(self.request("DELETE", "/api/worlds/id", headers=headers)[0], 200)
        self.manager.delete_world.assert_called_once_with("id")
        self.manager.start_image.return_value = {"id": "bot"}
        bearer = {"Authorization": f"Bearer {self.manager.console_api_token}"}
        self.assertEqual(self.request("GET", "/api/images", headers=bearer)[0], 200)
        self.assertEqual(self.request("POST", "/api/images/bot/start", {}, bearer)[0], 200)
        self.manager.start_image.assert_called_once_with("bot", round_id=None, log_file=None)
        self.assertEqual(self.request("GET", "/proxy/dashboard/id/", headers=bearer)[0], 401)
        self.assertEqual(self.request("GET", "/api/images", headers={"Authorization": "Bearer wrong"})[0], 401)
        token = self.manager.console_api_token
        console_app.make_handler(self.manager, auth_pass="private-password")
        self.assertEqual(self.manager.console_api_token, token)
        console_app.make_handler(self.manager, auth_pass="new-private-password")
        self.assertNotEqual(self.manager.console_api_token, token)

    def test_dashboard_download_streams_and_preserves_attachment(self):
        cookie = self.login()
        self.manager.get_dashboard_target.return_value = ("localhost", 9000)
        payload = b'{"turnNo":1}\n' * 20000
        source = io.BytesIO(payload)
        upstream = mock.Mock()
        upstream.status = 200
        upstream.getheader.side_effect = lambda name: {
            "Content-Disposition": "attachment; filename=round.jsonl",
            "Content-Type": "application/x-ndjson",
            "Content-Length": str(len(payload)),
        }.get(name)
        upstream.read.side_effect = source.read
        with mock.patch.object(console_app.http.client, "HTTPConnection") as connect:
            connect.return_value.getresponse.return_value = upstream
            status, headers, body = self.request(
                "GET", "/proxy/dashboard/id/api/download?file=round.jsonl", headers={"Cookie": cookie}
            )
        self.assertEqual(status, 200)
        self.assertEqual(body, payload)
        self.assertEqual(headers["Content-Disposition"], "attachment; filename=round.jsonl")
        self.assertTrue(all(call.args == (65536,) for call in upstream.read.call_args_list))
        connect.return_value.close.assert_called_once()

    def test_scheduler_clients_keep_game_and_console_credentials_separate(self):
        for world in ("snake3d", "datsescape"):
            spec = importlib.util.spec_from_file_location(
                f"scheduler_{world}", CORE.parent / "round_runners" / world / "scheduler.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with mock.patch.object(module.http.client, "HTTPConnection") as connection:
                response = connection.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = b"{}"
                response.getheader.return_value = ""
                module.HttpJsonClient("http://console", console_token="service-secret").request("GET", "/api/images")
                headers = connection.return_value.request.call_args.kwargs["headers"]
                self.assertEqual(headers["Authorization"], "Bearer service-secret")
                self.assertNotIn("X-Auth-Token", headers)
                module.HttpJsonClient("http://game", "game-secret").request("GET", "/api/rounds")
                headers = connection.return_value.request.call_args.kwargs["headers"]
                self.assertEqual(headers["X-Auth-Token"], "game-secret")
                self.assertNotIn("Authorization", headers)

    def test_service_token_only_passed_to_scheduler_environment(self):
        manager = BotManager.__new__(BotManager)
        manager.console_api_token = "service-secret"
        manager.root_dir = Path("/private/tmp")
        for kind in ("scheduler", "bot", "dashboard", "visualizer"):
            with mock.patch("runners.subprocess.run") as run, \
                 mock.patch("runners.build_bot_script_args", return_value=[]), \
                 mock.patch("runners.threading.Thread"), \
                 mock.patch("runners.subprocess.Popen"):
                run.return_value.returncode = 0
                run.return_value.stdout = "container-id"
                manager._spawn_docker(ImageRuntime("id"), {
                    "id": "id", "kind": kind, "world_slug": "snake3d",
                    "team_name": "team", "host_url": "http://game",
                }, "")
                args, kwargs = run.call_args
                self.assertNotIn("service-secret", " ".join(args[0]))
                self.assertEqual("BOT_CONSOLE_API_TOKEN" in args[0], kind == "scheduler")
                if kind == "scheduler":
                    self.assertEqual(kwargs["env"]["BOT_CONSOLE_API_TOKEN"], "service-secret")


if __name__ == "__main__":
    unittest.main()
