from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CONSOLE_DIR = Path(__file__).resolve().parents[1]
CONSOLE_ROOT = CONSOLE_DIR.parent
for p in (
    CONSOLE_DIR,
    CONSOLE_ROOT / "dashboards" / "snake3d",
    CONSOLE_ROOT / "round_runners" / "snake3d",
    CONSOLE_ROOT / "visualizers" / "snake3d",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from console_app import make_handler  # noqa: E402
from dashboard import analyze_rounds, analyze_stats  # noqa: E402
from runners import BotManager, build_bot_script_args, resolve_docker_image, resolve_entrypoint  # noqa: E402
from scheduler import decide_scheduler_action  # noqa: E402
from storage import mask_token  # noqa: E402
from visualizer import get_frame_payload, list_jsonl_files  # noqa: E402


DUMMY_BOT_SCRIPT = """import argparse, pathlib, time
p = argparse.ArgumentParser()
p.add_argument("--host")
p.add_argument("--token", default="")
p.add_argument("--output", default="")
p.add_argument("--max-rps", type=float, default=2.5)
args, _ = p.parse_known_args()
if args.output:
    out_p = pathlib.Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text('{"tick": 1}\\n', encoding="utf-8")
print(f"BOT_READY host={args.host} token={args.token} rps={args.max_rps} out={args.output}", flush=True)
while True:
    time.sleep(0.1)
"""


class BotConsoleTests(unittest.TestCase):
    def test_helpers_and_masking(self) -> None:
        self.assertEqual(mask_token(""), "")
        self.assertEqual(mask_token("short"), "***")
        self.assertEqual(mask_token("1234567890abcdef"), "1234...cdef")

        args = build_bot_script_args(
            {
                "id": "i1",
                "name": "s1",
                "world_slug": "snake3d",
                "script_path": "console/bots/snake3d/bot.py",
                "host_name": "dev",
                "host_url": "https://games.datsteam.dev",
                "host_token": "secret-token-1234",
                "round_id": "r1",
                "max_rps": 2.5,
                "collect_suspicious": True,
                "suspicious_radius": 15,
                "extra_args": "",
                "record_jsonl": "",
            },
            Path("/app"),
            output_path="logs/snake3d/s1/round_1.jsonl",
        )
        self.assertIn("console/bots/snake3d/bot.py", args)
        self.assertIn("logs/snake3d/s1/round_1.jsonl", args)
        self.assertIn("--collect-suspicious", args)
        self.assertIn("15", args)

        self.assertEqual(
            resolve_entrypoint({"kind": "dashboard", "world_slug": "snake3d", "script_path": ""}),
            "console/dashboards/snake3d/dashboard.py",
        )
        self.assertEqual(
            resolve_entrypoint({"kind": "scheduler", "world_slug": "snake3d", "script_path": ""}),
            "console/round_runners/snake3d/scheduler.py",
        )
        self.assertEqual(
            resolve_entrypoint({"kind": "visualizer", "world_slug": "snake3d", "script_path": ""}),
            "console/visualizers/snake3d/visualizer.py",
        )
        self.assertEqual(resolve_docker_image({"kind": "bot"}), "datsescape-bot:local")
        self.assertEqual(resolve_docker_image({"kind": "dashboard"}), "datsescape-dashboard:local")
        self.assertEqual(resolve_docker_image({"kind": "scheduler"}), "datsescape-round-runner:local")
        self.assertEqual(resolve_docker_image({"kind": "visualizer"}), "datsescape-visualizer:local")

    def test_world_team_host_image_runner_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "console.db"

            def fake_run(cmd, *args, **kwargs):
                res = mock.MagicMock()
                res.returncode = 0
                res.stderr = ""
                if cmd[:2] == ["docker", "run"]:
                    res.stdout = "abcdef1234567890\n"
                elif cmd[:2] == ["docker", "inspect"]:
                    res.stdout = "0\n"
                else:
                    res.stdout = ""
                return res

            def fake_popen(cmd, *args, **kwargs):
                stop_ev = mock.MagicMock()
                lines = [
                    "BOT_READY host=http://127.0.0.1:9999 token=579b8a48-2f2b-4f92-88dc-d7f25fd4b1c2\n"
                ]

                class FakeStdout:
                    def __init__(self):
                        self._idx = 0
                        self._closed = False

                    def __iter__(self):
                        return self

                    def __next__(self):
                        if self._closed:
                            raise StopIteration
                        if self._idx < len(lines):
                            val = lines[self._idx]
                            self._idx += 1
                            return val
                        import threading
                        if not hasattr(self, "_ev"):
                            self._ev = threading.Event()
                        self._ev.wait(timeout=5.0)
                        raise StopIteration

                    def close(self):
                        self._closed = True
                        if hasattr(self, "_ev"):
                            self._ev.set()

                proc = mock.MagicMock()
                proc.stdout = FakeStdout()
                proc.poll.return_value = None
                proc.terminate.side_effect = proc.stdout.close
                proc.kill.side_effect = proc.stdout.close
                proc.wait.return_value = 0
                return proc

            with (
                mock.patch("runners.subprocess.run", side_effect=fake_run),
                mock.patch("runners.subprocess.Popen", side_effect=fake_popen),
                mock.patch.object(BotManager, "_reconcile_running_containers"),
            ):
                mgr = BotManager(root_dir=root, db_path=db_path)
                self.assertTrue(any(w["id"] == "snake3d" for w in mgr.list_worlds()))
                self.assertTrue((root / "logs" / "snake3d").is_dir())
                self.assertTrue((root / "logs" / "datsescape").is_dir())

                team = mgr.create_team({"world_id": "snake3d", "name": "stadteam"})
                host = mgr.create_host(
                    {
                        "world_id": "snake3d",
                        "team_id": team["id"],
                        "name": "test",
                        "host_url": "http://127.0.0.1:9999",
                        "token": "579b8a48-2f2b-4f92-88dc-d7f25fd4b1c2",
                    }
                )
                self.assertEqual(host["token_masked"], "579b...b1c2")

                img1 = mgr.create_image(
                    {
                        "world_id": "snake3d",
                        "team_id": team["id"],
                        "host_id": host["id"],
                        "name": "snake-test-1",
                        "log_name": "my_run",
                        "round_id": "r-42",
                        "max_rps": 2.5,
                        "restart_policy": "no",
                    }
                )
                img_id = img1["id"]
                self.assertTrue((root / "logs" / "snake3d" / "my_run").is_dir())

                started = mgr.start_image(img_id)
                self.assertEqual(started["status"], "running")
                self.assertEqual(started["container_id"], "abcdef123456")
                self.assertEqual(started["current_log_file"], "logs/snake3d/my_run/round_1.jsonl")

                logs = "\n".join(mgr.get_logs(img_id))
                self.assertIn("Started container", logs)
                self.assertNotIn("579b8a48-2f2b-4f92-88dc-d7f25fd4b1c2", logs)

                updated = mgr.update_image(img_id, {"max_rps": 4.0, "round_id": "r-43"})
                self.assertTrue(updated["pending_restart"])

                # Создаём round_1.jsonl, чтобы проверить автоинкремент на round_2.jsonl при рестарте
                (root / "logs" / "snake3d" / "my_run" / "round_1.jsonl").write_text("", encoding="utf-8")
                restarted = mgr.restart_image(img_id)
                self.assertEqual(restarted["status"], "running")
                self.assertFalse(restarted["pending_restart"])
                self.assertEqual(restarted["restarts"], 1)
                self.assertEqual(restarted["current_log_file"], "logs/snake3d/my_run/round_2.jsonl")

                # На один мир можно запустить только один bot, но dashboard того же мира может работать параллельно
                img2 = mgr.create_image(
                    {
                        "world_id": "snake3d",
                        "team_id": team["id"],
                        "host_id": host["id"],
                        "name": "snake-test-2",
                        "restart_policy": "no",
                    }
                )
                with self.assertRaises(RuntimeError):
                    mgr.start_image(img2["id"])

                dash = mgr.create_image(
                    {
                        "world_id": "snake3d",
                        "team_id": team["id"],
                        "host_id": host["id"],
                        "name": "snake-dash",
                        "kind": "dashboard",
                        "dashboard_port": 8095,
                        "restart_policy": "no",
                    }
                )
                dash_started = mgr.start_image(dash["id"])
                self.assertEqual(dash_started["status"], "running")
                self.assertEqual(
                    mgr.get_dashboard_target(dash["id"]),
                    (f"datsescape-bot-{dash['id']}", 8095),
                )
                mgr.stop_image(dash["id"])
                mgr.stop_image(img_id)
                mgr.shutdown_all(stop_containers=True)

                mgr2 = BotManager(root_dir=root, db_path=db_path)
                imgs2 = mgr2.list_images("snake3d")
                self.assertEqual(len(imgs2), 3)
                self.assertEqual(imgs2[0]["max_rps"], 4.0)
                mgr2.shutdown_all(stop_containers=False)

    def test_snake3d_dashboard_analyzers(self) -> None:
        rounds = analyze_rounds(
            {
                "eventId": "ev-1",
                "now": "2026-12-10T10:00:00Z",
                "rounds": [
                    {
                        "name": "Round 1",
                        "status": "active",
                        "startAt": "2026-12-10T09:55:00Z",
                        "endAt": "2026-12-10T10:05:00Z",
                        "duration": 600,
                    },
                    {
                        "name": "Round 2",
                        "status": "pending",
                        "startAt": "2026-12-10T10:15:00Z",
                        "endAt": "2026-12-10T10:25:00Z",
                        "duration": 600,
                    },
                ],
            }
        )
        self.assertEqual(rounds["active_round"]["name"], "Round 1")
        self.assertEqual(rounds["active_round"]["seconds_to_end"], 300)
        self.assertEqual(rounds["next_round"]["name"], "Round 2")
        self.assertEqual(rounds["next_round"]["seconds_to_start"], 900)

        stats = analyze_stats(
            {
                "total": {
                    "players": [
                        {"player": "Alpha", "score": 500, "attempt": 2},
                        {"player": "stadteam", "score": 1200, "attempt": 3},
                    ]
                },
                "realms": {},
                "achieves": [],
            },
            team_name="stadteam",
        )
        self.assertEqual(stats["our_total"]["rank"], 1)
        self.assertEqual(stats["our_total"]["score"], 1200)

    def test_snake3d_scheduler_decisions(self) -> None:
        base_img = {
            "id": "bot1",
            "name": "s-bot",
            "world_slug": "snake3d",
            "log_dir": "logs/snake3d/s-bot",
            "status": "stopped",
            "round_id": "",
        }
        active_rounds = {
            "active_round": {"name": "Round 1", "seconds_to_end": 120},
            "next_round": None,
        }
        act, rname, lfile = decide_scheduler_action(active_rounds, base_img)
        self.assertEqual(act, "start")
        self.assertEqual(rname, "Round 1")
        self.assertEqual(lfile, "logs/snake3d/s-bot/Round_1.jsonl")

        running_same = {**base_img, "status": "running", "round_id": "Round 1"}
        act2, _, _ = decide_scheduler_action(active_rounds, running_same)
        self.assertEqual(act2, "noop")

        next_active = {
            "active_round": {"name": "Round 2", "seconds_to_end": 300},
            "next_round": None,
        }
        act3, rname3, lfile3 = decide_scheduler_action(next_active, running_same)
        self.assertEqual(act3, "rotate")
        self.assertEqual(rname3, "Round 2")
        self.assertEqual(lfile3, "logs/snake3d/s-bot/Round_2.jsonl")

        idle_rounds = {
            "active_round": None,
            "next_round": {"name": "Round 3", "seconds_to_start": 600},
        }
        act4, _, _ = decide_scheduler_action(idle_rounds, running_same)
        self.assertEqual(act4, "stop")

    def test_snake3d_web_visualizer_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs" / "snake3d" / "run1"
            log_dir.mkdir(parents=True)
            f1 = log_dir / "Round_1.jsonl"
            f1.write_text(
                '{"type":"meta","game":"snake3d"}\n'
                '{"turn":1,"points":10,"snakes":[{"id":"s1","status":"alive","geometry":[[1,2,3]]}]}\n'
                '{"turn":2,"points":25,"snakes":[{"id":"s1","status":"alive","geometry":[[2,2,3]]}]}\n',
                encoding="utf-8",
            )
            files = list_jsonl_files(root / "logs" / "snake3d")
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["label"], "run1/Round_1.jsonl")

            live = get_frame_payload(f1, -1)
            self.assertEqual(live["total_frames"], 2)
            self.assertEqual(live["index"], 1)
            self.assertEqual(live["frame"]["points"], 25)

            first = get_frame_payload(f1, 0)
            self.assertEqual(first["index"], 0)
            self.assertEqual(first["frame"]["turn"], 1)

    def _call_handler(
        self, handler_cls: type, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
        req = (
            f"{method} {path} HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw_body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + raw_body
        s_client, s_server = socket.socketpair()
        try:
            s_client.sendall(req)
            s_client.shutdown(socket.SHUT_WR)
            handler_cls(s_server, ("127.0.0.1", 0), None)
            s_server.close()
            chunks: list[bytes] = []
            while True:
                data = s_client.recv(4096)
                if not data:
                    break
                chunks.append(data)
        finally:
            s_client.close()
            s_server.close()

        raw_resp = b"".join(chunks).decode("utf-8")
        head, _, resp_body = raw_resp.partition("\r\n\r\n")
        status_code = int(head.splitlines()[0].split()[1])
        return status_code, json.loads(resp_body)

    def test_http_api_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = BotManager(root_dir=root, db_path=root / "console.db")
            handler_cls = make_handler(mgr, auth_enabled=False)
            try:
                st, w_resp = self._call_handler(
                    handler_cls,
                    "PATCH",
                    "/api/worlds/datsescape",
                    {"name": "DatsEscape Prod"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(w_resp["world"]["name"], "DatsEscape Prod")

                st, t_resp = self._call_handler(
                    handler_cls,
                    "POST",
                    "/api/teams",
                    {"world_id": "datsescape", "name": "team-1"},
                )
                self.assertEqual(st, 201)
                tid = t_resp["team"]["id"]

                st, h_resp = self._call_handler(
                    handler_cls,
                    "POST",
                    "/api/hosts",
                    {
                        "world_id": "datsescape",
                        "team_id": tid,
                        "name": "prod",
                        "host_url": "https://games.datsteam.dev",
                        "token": "abcd1234efgh5678",
                    },
                )
                self.assertEqual(st, 201)
                self.assertEqual(h_resp["host"]["token_masked"], "abcd...5678")
                hid = h_resp["host"]["id"]

                st, i_resp = self._call_handler(
                    handler_cls,
                    "POST",
                    "/api/images",
                    {
                        "world_id": "datsescape",
                        "team_id": tid,
                        "host_id": hid,
                        "name": "de-prod-1",
                    },
                )
                self.assertEqual(st, 201)
                self.assertEqual(i_resp["image"]["token_masked"], "abcd...5678")
                self.assertEqual(i_resp["image"]["host_url"], "https://games.datsteam.dev")
            finally:
                mgr.shutdown_all()


    def test_http_auth_blocks_unauthenticated_and_allows_login(self) -> None:
        import http.client
        import threading
        from http.server import ThreadingHTTPServer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = BotManager(root_dir=root, db_path=root / "console.db")
            handler_cls = make_handler(mgr, auth_enabled=True, auth_user="admin", auth_pass="s3cr3t")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                conn.request("GET", "/")
                r1 = conn.getresponse()
                body1 = r1.read().decode("utf-8")
                self.assertEqual(r1.status, 401)
                self.assertIn("Sign In", body1)

                conn.request("GET", "/api/worlds")
                r2 = conn.getresponse()
                r2.read()
                self.assertEqual(r2.status, 401)

                conn.request("POST", "/api/login", body=json.dumps({"username": "admin", "password": "wrong"}), headers={"Content-Type": "application/json"})
                r3 = conn.getresponse()
                r3.read()
                self.assertEqual(r3.status, 401)

                conn.request("POST", "/api/login", body=json.dumps({"username": "admin", "password": "s3cr3t"}), headers={"Content-Type": "application/json"})
                r4 = conn.getresponse()
                r4.read()
                self.assertEqual(r4.status, 200)
                set_cookie = r4.getheader("Set-Cookie") or ""
                self.assertIn("HttpOnly", set_cookie)
                cookie_kv = set_cookie.split(";", 1)[0]

                conn.request("GET", "/api/worlds", headers={"Cookie": cookie_kv})
                r5 = conn.getresponse()
                r5.read()
                self.assertEqual(r5.status, 200)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
