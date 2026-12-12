#!/usr/bin/env python3
"""Бот для DatsEscape: GET /api/arena -> планирование -> POST /api/move + live JSONL."""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import sys
import time
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any

try:
    from .planner import MapMemory, plan_moves_with_paths
except ImportError:  # Running bot.py directly from this checkpoint directory.
    from planner import MapMemory, plan_moves_with_paths


class RateLimiter:
    def __init__(self, max_rps: float = 2.5) -> None:
        self.max_rps = max(0.5, max_rps)
        self._timestamps: deque[float] = deque()

    def update_from_server_limit(self, server_limit: float) -> None:
        if server_limit > 0:
            self.max_rps = min(self.max_rps, max(0.5, server_limit * 0.85))

    def acquire(self) -> None:
        window = 1.02
        max_in_window = max(1, int(self.max_rps))
        min_gap = 0.05
        while True:
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= window:
                self._timestamps.popleft()
            wait_win = (window - (now - self._timestamps[0]) + 0.01) if len(self._timestamps) >= max_in_window else 0.0
            wait_gap = max(0.0, min_gap - (now - self._timestamps[-1])) if self._timestamps else 0.0
            wait = max(wait_win, wait_gap)
            if wait <= 0.0:
                self._timestamps.append(now)
                return
            time.sleep(wait)


class KeepAliveClient:
    def __init__(self, host: str, token: str, timeout: float = 2.5) -> None:
        parsed = urllib.parse.urlparse(host.strip())
        self.scheme = parsed.scheme or "https"
        self.netloc = parsed.netloc
        self.base_path = parsed.path.rstrip("/")
        self.token = token.strip()
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = (
                http.client.HTTPSConnection(self.netloc, timeout=self.timeout)
                if self.scheme == "https"
                else http.client.HTTPConnection(self.netloc, timeout=self.timeout)
            )
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def request_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], float | None]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "X-Auth-Token": self.token,
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"

        full_path = f"{self.base_path}/{path.lstrip('/')}"
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, full_path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}")
                enc = (resp.getheader("Content-Encoding") or "").lower()
                if "gzip" in enc or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                lim = resp.getheader("x-ratelimit-limit")
                data = json.loads(raw.decode("utf-8")) if raw else {}
                return data, (float(lim) if lim and lim.isdigit() else None)
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


def append_jsonl(output_path: Path, state: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(state, ensure_ascii=False) + "\n")
        f.flush()


def memory_snapshot_path(log_dir: Path, round_id: str) -> Path:
    return log_dir / f"{_safe_filename(round_id) or 'round'}.memory.json"


def save_memory_snapshot(snap_path: Path, memory: MapMemory, round_id: str) -> None:
    if not round_id:
        return
    try:
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = snap_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(memory.to_snapshot(round_id), separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_path, snap_path)
    except OSError:
        pass


def load_memory_snapshot(snap_path: Path, memory: MapMemory, round_id: str) -> int:
    try:
        data = json.loads(snap_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(data, dict) or str(data.get("round_id", "")) != round_id:
        return 0
    return memory.turn if memory.load_snapshot(data) else 0


def hydrate_map_memory(memory: MapMemory, log_path: Path, round_id: str, min_turn: int = 0) -> int:
    """Replay observations without requiring cp_1-specific memory methods."""
    restored = 0
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    frame = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(frame, dict) or str(frame.get("roundId", "")) != round_id:
                    continue
                if int(frame.get("turnNo") or 0) < min_turn:
                    continue
                memory.update(frame)
                if frame.get("bot_command_accepted") is not False:
                    command = frame.get("bot_command")
                    if not isinstance(command, dict):
                        # Old recordings only kept the longer preview route.
                        actions = []
                        for mouse in frame.get("mice", []):
                            path = list((frame.get("bot_paths") or {}).get(str(mouse["id"]), []))
                            if path and path[0] == mouse.get("position"):
                                path.pop(0)
                            actions.append({"id": mouse["id"], "path": path[:int(mouse.get("speed") or 5)]})
                        command = {"mice": actions}
                    memory.remember_command(command, int(frame.get("turnNo") or 0))
                restored += 1
    except OSError:
        pass
    return restored


def resolve_token(args: argparse.Namespace) -> str:
    if args.token:
        return args.token.strip()
    for key in ("DATS_TOKEN", "DATS_TEST_TOKEN", "DATS_PROD_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    raise SystemExit("Не задан токен: укажите --token или DATS_TOKEN в .env")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DatsEscape Bot")
    p.add_argument("--host", default=os.environ.get("ARENA_HOST", "https://games.datsteam.dev"))
    p.add_argument("--arena-path", default="/api/arena")
    p.add_argument("--move-path", default="/api/move")
    p.add_argument("--token", default="")
    p.add_argument("--output", default=os.environ.get("BOT_OUTPUT", "logs/datsescape/datsescape_bot.jsonl"))
    p.add_argument("--max-rps", type=float, default=2.5)
    p.add_argument("--once", action="store_true")
    return p.parse_args(argv)


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())


def resolve_active_round_name(
    client: KeepAliveClient, limiter: RateLimiter, rounds_path: str = "/api/rounds"
) -> str:
    try:
        limiter.acquire()
        data, _ = client.request_json("GET", rounds_path)
    except Exception:
        return ""
    rounds = data.get("rounds") if isinstance(data, dict) else None
    if not isinstance(rounds, list):
        return ""
    for r in rounds:
        if isinstance(r, dict) and str(r.get("status", "")).lower() == "active":
            name = str(r.get("name", "")).strip()
            if name:
                return name
    return ""


def run_bot(args: argparse.Namespace) -> None:
    token = resolve_token(args)
    client = KeepAliveClient(args.host, token)
    limiter = RateLimiter(args.max_rps)
    memory = MapMemory()
    out_path = Path(args.output)
    snap_path: Path | None = None
    last_acted_turn: int | None = None
    last_round_id: str = ""

    print(f"[DatsEscape Bot] host={args.host} output={out_path} max_rps={args.max_rps}", flush=True)

    while True:
        try:
            limiter.acquire()
            arena, srv_lim = client.request_json("GET", args.arena_path)
            if srv_lim is not None:
                limiter.update_from_server_limit(srv_lim)

            round_id = str(arena.get("roundId", ""))
            turn_no = arena.get("turnNo")
            next_turn_in = float(arena.get("nextTurnIn") or 0.5)

            if round_id and round_id != last_round_id:
                memory = MapMemory()
                last_round_id = round_id
                last_acted_turn = None
                round_name = resolve_active_round_name(client, limiter)
                safe_name = _safe_filename(round_name or round_id)
                if safe_name:
                    out_path = out_path.parent / f"{safe_name}.jsonl"
                snap_path = memory_snapshot_path(out_path.parent, round_id)
                restored = load_memory_snapshot(snap_path, memory, round_id)
                if out_path.exists():
                    restored += hydrate_map_memory(memory, out_path, round_id, min_turn=(memory.turn + 1 if restored else 0))
                print(
                    f"[DatsEscape Bot] Round={round_id} name={round_name or '-'} output={out_path} snap={snap_path.name} restored={restored}",
                    flush=True,
                )

            if isinstance(turn_no, int) and turn_no == last_acted_turn:
                if args.once:
                    return
                time.sleep(max(0.05, min(next_turn_in, 0.35)))
                continue

            t0 = time.monotonic()
            cmd_payload, bot_paths = plan_moves_with_paths(arena, memory)
            calc_ms = (time.monotonic() - t0) * 1000.0

            if cmd_payload.get("mice") or cmd_payload.get("recall"):
                limiter.acquire()
                move_resp, _ = client.request_json("POST", args.move_path, cmd_payload)
                errs = move_resp.get("errors") or []
            else:
                errs = []

            if errs:
                memory.last_sent_paths.clear()
                memory.last_command_turn = None

            state_for_log = dict(arena)
            state_for_log["bot_paths"] = bot_paths
            state_for_log["bot_command"] = cmd_payload
            state_for_log["bot_command_accepted"] = not bool(errs)
            state_for_log["bot_command_errors"] = errs
            if memory.squad_state or memory.branch_plan:
                public_plan = memory.branch_plan or memory.squad_state
                state_for_log['bot_squad'] = {k:public_plan.get(k) for k in
                                             ('phase','goal','anchor','reason','members','destination','mission')}
                state_for_log['bot_objectives'] = memory.squad_objectives
                if memory.branch_plan:
                    state_for_log['bot_strategy'] = memory.branch_plan
            if hasattr(memory, "mouse_roles"):
                state_for_log["bot_roles"] = dict(memory.mouse_roles)
            if hasattr(memory, "generation"):
                state_for_log["bot_generation"] = memory.generation
            append_jsonl(out_path, state_for_log)
            if snap_path is not None:
                save_memory_snapshot(snap_path, memory, round_id)
            if isinstance(turn_no, int):
                last_acted_turn = turn_no

            mice_count = len(arena.get("mice") or [])
            cmds_count = len(cmd_payload.get("mice") or [])
            print(
                f"turn={turn_no} mice={mice_count} cmds={cmds_count} calc={calc_ms:.1f}ms next={next_turn_in:.2f}s errs={errs}",
                flush=True,
            )
            if args.once:
                return
            time.sleep(max(0.05, next_turn_in - 0.12))
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] {exc}", file=sys.stderr, flush=True)
            if args.once:
                return
            time.sleep(1.0)


def main() -> None:
    run_bot(parse_args())


if __name__ == "__main__":
    main()
