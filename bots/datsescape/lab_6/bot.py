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
    from . import config as bot_config
    from . import warmstart
    from .planner import MapMemory, plan_moves_with_paths
except ImportError:  # запуск bot.py напрямую из папки чекпоинта
    import config as bot_config
    import warmstart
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
        attempts = 2 if method.upper() == "GET" else 1
        for attempt in range(attempts):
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
                if attempt == attempts - 1:
                    raise
        raise RuntimeError("unreachable")


def append_jsonl(output_path: Path, state: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(state, ensure_ascii=False) + "\n")
        f.flush()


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
    p.add_argument("--no-warm-start", action="store_true", help="не восстанавливать память из логов раунда")
    p.add_argument(
        "--flags",
        default=os.environ.get("DATS_FLAGS", ""),
        help="переключатели поведения, напр. 'all=0' (legacy) или 'ball_rails=0'",
    )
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
    bot_config.configure(getattr(args, "flags", ""))
    token = resolve_token(args)
    client = KeepAliveClient(args.host, token)
    limiter = RateLimiter(args.max_rps)
    memory = MapMemory()
    out_path = Path(args.output)
    last_acted_turn: int | None = None
    last_round_id: str = ""

    print(
        f"[DatsEscape Bot] host={args.host} output={out_path} max_rps={args.max_rps} "
        f"flags={bot_config.flags_dict()}",
        flush=True,
    )

    while True:
        try:
            limiter.acquire()
            arena, srv_lim = client.request_json("GET", args.arena_path)
            received_at = time.monotonic()
            if srv_lim is not None:
                limiter.update_from_server_limit(srv_lim)

            round_id = str(arena.get("roundId", ""))
            turn_no = arena.get("turnNo")
            next_turn_in = max(0.0,float(arena.get("nextTurnIn",0.5)))
            deadline = received_at + next_turn_in

            if round_id and round_id != last_round_id:
                last_round_id = round_id
                last_acted_turn = None
                # Тёплый старт: если раунд уже идёт, восстанавливаем память из записанных кадров
                if isinstance(turn_no, int) and turn_no > 1 and not args.no_warm_start:
                    t_ws = time.monotonic()
                    n_ws = warmstart.warm_start(memory, out_path.parent.parent, round_id, before_turn=turn_no)
                    print(
                        f"[DatsEscape Bot] warm start: {n_ws} frames, cells={len(memory.cells)} "
                        f"safe={len(memory.verified_safe)} in {(time.monotonic() - t_ws) * 1000:.0f}ms",
                        flush=True,
                    )
                round_name = resolve_active_round_name(client, limiter)
                safe_name = _safe_filename(round_name or round_id)
                if safe_name:
                    out_path = out_path.parent / f"{safe_name}.jsonl"
                print(
                    f"[DatsEscape Bot] Round={round_id} name={round_name or '-'} output={out_path}",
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

            # A POST may have succeeded even if its response was lost. Never
            # re-submit this turn from the outer exception/reconnect loop.
            if isinstance(turn_no, int):
                last_acted_turn = turn_no
            accepted: bool | None = True
            status = "not_needed"
            errs = []
            if cmd_payload.get("mice") or cmd_payload.get("recall"):
                limiter.acquire()
                if time.monotonic() >= deadline - 0.05:
                    accepted=False;status="expired";errs=["turn deadline passed before submission"]
                else:
                    try:
                        move_resp, _ = client.request_json("POST", args.move_path, cmd_payload)
                        errs = move_resp.get("errors") or []
                        if move_resp.get("error"):
                            errs = [*errs,str(move_resp["error"])]
                        accepted=not bool(errs);status="accepted" if accepted else "rejected"
                    except Exception as exc:
                        errs=[str(exc)]
                        accepted=False if str(exc).startswith("HTTP 4") else None
                        status="rejected" if accepted is False else "unknown"
                        print(f"[Error] {exc}",file=sys.stderr,flush=True)
            if accepted is not True:
                memory.last_sent_paths.clear()

            state_for_log = dict(arena)
            state_for_log["bot_paths"] = bot_paths
            state_for_log["bot_command"] = cmd_payload
            state_for_log["bot_command_accepted"] = accepted
            state_for_log["bot_command_status"] = status
            state_for_log["bot_command_errors"] = errs
            state_for_log["bot_roles"] = dict(memory.mouse_roles)
            state_for_log["bot_generation"] = memory.generation
            state_for_log["bot_flags"] = bot_config.flags_dict()
            state_for_log["bot_calc_ms"] = round(calc_ms, 1)
            append_jsonl(out_path, state_for_log)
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
            time.sleep(max(0.05, deadline - time.monotonic() + 0.02))
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] {exc}", file=sys.stderr, flush=True)
            if args.once:
                return
            time.sleep(1.0)


def main() -> None:
    run_bot(parse_args())


if __name__ == "__main__":
    main()
