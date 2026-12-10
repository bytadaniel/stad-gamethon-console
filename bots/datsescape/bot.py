#!/usr/bin/env python3
"""Каркас бота для DatsEscape: keep-alive HTTP, RateLimiter, RoundManager, live JSONL."""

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

from planner import plan_moves, predict_next_state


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
    def __init__(self, host: str, move_path: str, token: str, timeout: float = 2.0) -> None:
        parsed = urllib.parse.urlparse(host.strip())
        self.scheme = parsed.scheme or "https"
        self.netloc = parsed.netloc
        self.path = f"{parsed.path.rstrip('/')}/{move_path.lstrip('/')}"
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

    def post_json(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float | None]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "X-Auth-Token": self.token,
            "Content-Type": "application/json",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request("POST", self.path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}")
                enc = (resp.getheader("Content-Encoding") or "").lower()
                if "gzip" in enc or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                lim = resp.getheader("x-ratelimit-limit")
                return json.loads(raw.decode("utf-8")), (float(lim) if lim and lim.isdigit() else None)
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


class RoundManager:
    def __init__(self, base_output: Path) -> None:
        self.base_output = base_output
        self.round_num = 1
        self.current_path = base_output
        self.round_active = False
        self._last_turn: int | None = None

    def on_state(self, state: dict[str, Any]) -> bool:
        turn = state.get("turn")
        is_new = (not self.round_active and self._last_turn is not None) or (
            isinstance(turn, int) and self._last_turn is not None and turn < self._last_turn
        )
        self.round_active = True
        if isinstance(turn, int):
            self._last_turn = turn
        if is_new:
            self.round_num += 1
            ts = time.strftime("%Y%m%d_%H%M%S")
            self.current_path = self.base_output.parent / f"r{self.round_num}_{ts}_{self.base_output.name}"
            return True
        return False

    def on_round_ended_error(self, err_msg: str) -> bool:
        low = err_msg.lower()
        if any(k in low for k in ("round", "finished", "ended", "not started", "no active", "http 404", "http 400")):
            if self.round_active:
                self.round_active = False
                return True
        return False


def append_jsonl(output_path: Path, state: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(state, ensure_ascii=False) + "\n")
        f.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DatsEscape Bot")
    p.add_argument("--host", default=os.environ.get("ARENA_HOST", "https://games.datsteam.dev"))
    p.add_argument("--move-path", default="/api/move")
    p.add_argument("--token", default=os.environ.get("DATS_TOKEN", ""))
    p.add_argument("--output", default=os.environ.get("BOT_OUTPUT", "logs/datsescape/datsescape_bot.jsonl"))
    p.add_argument("--max-rps", type=float, default=2.5)
    p.add_argument("--once", action="store_true")
    return p.parse_args(argv)


def run_bot(args: argparse.Namespace) -> None:
    if not args.token.strip():
        raise SystemExit("Не задан токен: укажите --token или DATS_TOKEN в .env")
    client = KeepAliveClient(args.host, args.move_path, args.token)
    limiter = RateLimiter(args.max_rps)
    round_mgr = RoundManager(Path(args.output))
    predicted_cmd: dict[str, Any] = {}
    last_logged_turn: int | None = None

    while True:
        try:
            limiter.acquire()
            state, srv_lim = client.post_json(predicted_cmd)
            if srv_lim is not None:
                limiter.update_from_server_limit(srv_lim)
            if round_mgr.on_state(state):
                predicted_cmd = {}
                last_logged_turn = None
                print(f"[ROUND #{round_mgr.round_num} START] -> {round_mgr.current_path}", flush=True)

            turn = state.get("turn")
            remain_ms = int(state.get("tickRemainMs") or 0)
            if isinstance(turn, int) and turn != last_logged_turn:
                append_jsonl(round_mgr.current_path, state)
                last_logged_turn = turn

            if not args.once and remain_ms < 180:
                time.sleep(max(0.03, (remain_ms + 30) / 1000.0))
                continue

            refined_cmd = plan_moves(state)
            active_cmd = predicted_cmd
            if refined_cmd and refined_cmd != predicted_cmd and remain_ms > 180:
                limiter.acquire()
                after_state, _ = client.post_json(refined_cmd)
                remain_ms = int(after_state.get("tickRemainMs") or remain_ms)
                active_cmd = refined_cmd

            predicted_cmd = plan_moves(predict_next_state(state, active_cmd))
            print(f"turn={turn} remain={remain_ms}ms", flush=True)
            if args.once:
                return
            time.sleep(max(0.03, (remain_ms + 30) / 1000.0))
        except Exception as exc:  # noqa: BLE001
            err_str = str(exc)
            print(f"[Error] {err_str}", file=sys.stderr, flush=True)
            if round_mgr.on_round_ended_error(err_str):
                predicted_cmd = {}
                last_logged_turn = None
                if args.once:
                    return
                time.sleep(2.0)
                continue
            if args.once:
                return
            time.sleep(0.35 if "HTTP 429" in err_str else 0.25)


if __name__ == "__main__":
    run_bot(parse_args())
