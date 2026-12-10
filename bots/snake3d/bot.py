#!/usr/bin/env python3
"""Автономный бот для Snake3D API (DatsNewWay) с rate-limiter и live JSONL-выводом."""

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

from pathfinder import Vec3, plan_moves_with_paths, predict_next_state


class RateLimiter:
    """Скользящее окно запросов (не более max_rps в секунду)."""

    def __init__(self, max_rps: float = 2.5) -> None:
        self.max_rps = max(0.5, max_rps)
        self._timestamps: deque[float] = deque()

    def update_from_server_limit(self, server_limit: float) -> None:
        if server_limit > 0:
            # Оставляем небольшой запас от жёсткого лимита сервера
            safe_cap = max(0.5, server_limit * 0.85)
            self.max_rps = min(self.max_rps, safe_cap)

    def acquire(self) -> None:
        window = 1.02
        max_in_window = max(1, int(self.max_rps))
        min_gap = 0.05

        while True:
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= window:
                self._timestamps.popleft()

            wait_for_window = 0.0
            if len(self._timestamps) >= max_in_window:
                wait_for_window = window - (now - self._timestamps[0]) + 0.01

            wait_for_gap = 0.0
            if self._timestamps:
                elapsed = now - self._timestamps[-1]
                if elapsed < min_gap:
                    wait_for_gap = min_gap - elapsed

            wait = max(wait_for_window, wait_for_gap)
            if wait <= 0.0:
                self._timestamps.append(now)
                return
            time.sleep(wait)


class Snake3DClient:
    """HTTP-клиент с keep-alive соединением для POST /api/move (gzip + X-Auth-Token)."""

    def __init__(self, host: str, token: str, timeout: float = 2.0) -> None:
        parsed = urllib.parse.urlparse(host.strip())
        self.scheme = parsed.scheme or "https"
        self.netloc = parsed.netloc
        base_path = parsed.path.rstrip("/")
        self.path = f"{base_path}/api/move"
        self.token = token.strip()
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.scheme == "https":
                self._conn = http.client.HTTPSConnection(self.netloc, timeout=self.timeout)
            else:
                self._conn = http.client.HTTPConnection(self.netloc, timeout=self.timeout)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def move(self, snakes_commands: list[dict[str, Any]]) -> tuple[dict[str, Any], float | None]:
        body = json.dumps({"snakes": snakes_commands}).encode("utf-8")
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
                    msg = raw.decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(f"HTTP {resp.status}: {msg}")
                encoding = (resp.getheader("Content-Encoding") or "").lower()
                if "gzip" in encoding or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                limit_hdr = resp.getheader("x-ratelimit-limit")
                server_limit = float(limit_hdr) if limit_hdr and limit_hdr.isdigit() else None
                return json.loads(raw.decode("utf-8")), server_limit
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


class SuspiciousTracker:
    """Отслеживает чистую дельту очков от поедания фиолетовых (suspicious) мандаринов."""

    def __init__(self) -> None:
        self.count: int = 0
        self.total_delta: int = 0
        self._prev_turn: int | None = None
        self._prev_points: int = 0
        self._prev_suspicious: set[Vec3] = set()
        self._prev_normal_pts: dict[Vec3, int] = {}
        self._prev_deaths: dict[str, int] = {}

    def update(self, state: dict[str, Any]) -> int | None:
        """Обновляет статистику по новому состоянию; возвращает дельту тика, если съеден suspicious."""
        turn = state.get("turn")
        if not isinstance(turn, int):
            return None
        if self._prev_turn == turn:
            return None

        cur_points = int(state.get("points") or 0)
        snakes = state.get("snakes") or ()
        cur_deaths = {s["id"]: int(s.get("deathCount") or 0) for s in snakes if "id" in s}

        tick_susp_delta: int | None = None
        if self._prev_turn is not None and turn == self._prev_turn + 1:
            any_died = any(
                cur_deaths.get(sid, 0) > self._prev_deaths.get(sid, 0) for sid in cur_deaths
            )
            eaten_susp_positions: list[Vec3] = []
            known_normal_gain = 0

            for s in snakes:
                if s.get("status") != "alive" or not s.get("geometry"):
                    continue
                h = tuple(int(x) for x in s["geometry"][0])
                head_pos: Vec3 = (h[0], h[1], h[2])
                if head_pos in self._prev_suspicious:
                    eaten_susp_positions.append(head_pos)
                elif head_pos in self._prev_normal_pts:
                    known_normal_gain += self._prev_normal_pts[head_pos]

            if eaten_susp_positions and not any_died:
                net_delta = (cur_points - self._prev_points) - known_normal_gain
                self.count += len(eaten_susp_positions)
                self.total_delta += net_delta
                tick_susp_delta = net_delta
                sign = "+" if net_delta >= 0 else ""
                tsign = "+" if self.total_delta >= 0 else ""
                print(
                    f"[SUSPICIOUS #{self.count}] turn={turn} pos={eaten_susp_positions} "
                    f"delta={sign}{net_delta} total_delta={tsign}{self.total_delta}",
                    flush=True,
                )

        # Сохраняем снимок для следующего тика
        special = state.get("specialFood") or {}
        self._prev_suspicious = {
            (int(c[0]), int(c[1]), int(c[2])) for c in (special.get("suspicious") or ())
        }
        self._prev_normal_pts = {}
        for item in state.get("food") or ():
            c = item["c"]
            pos: Vec3 = (int(c[0]), int(c[1]), int(c[2]))
            if pos not in self._prev_suspicious:
                self._prev_normal_pts[pos] = int(item.get("points") or 0)
        self._prev_points = cur_points
        self._prev_deaths = cur_deaths
        self._prev_turn = turn
        return tick_susp_delta


class RoundManager:
    """Детектирует завершение/начало раунда и переключает выходной JSONL-файл на новый префикс."""

    def __init__(self, base_output: Path) -> None:
        self.base_output = base_output
        self.round_num = 1
        self.current_path = base_output
        self.round_active = False
        self._last_turn: int | None = None
        self._last_snake_ids: tuple[str, ...] | None = None

    def _next_prefixed_path(self) -> Path:
        ts = time.strftime("%Y%m%d_%H%M%S")
        return self.base_output.parent / f"r{self.round_num}_{ts}_{self.base_output.name}"

    def on_state(self, state: dict[str, Any]) -> bool:
        """Проверяет смену раунда по `turn` и `snakes[].id`. Возвращает `True`, если начался новый раунд."""
        turn = state.get("turn")
        snake_ids = tuple(s["id"] for s in (state.get("snakes") or ()) if "id" in s)

        is_new_round = False
        if not self.round_active and self._last_turn is not None:
            is_new_round = True
        elif isinstance(turn, int) and self._last_turn is not None and turn < self._last_turn:
            is_new_round = True
        elif (
            self._last_snake_ids is not None
            and snake_ids
            and snake_ids != self._last_snake_ids
        ):
            is_new_round = True

        self.round_active = True
        if isinstance(turn, int):
            self._last_turn = turn
        if snake_ids:
            self._last_snake_ids = snake_ids

        if is_new_round:
            self.round_num += 1
            self.current_path = self._next_prefixed_path()
            return True
        return False

    def on_round_ended_error(self, err_msg: str) -> bool:
        """Фиксирует завершение раунда при ошибке API (400/404/no active round)."""
        low = err_msg.lower()
        ended = any(
            kw in low
            for kw in ("round", "finished", "ended", "not started", "no active", "http 404", "http 400")
        )
        if ended and self.round_active:
            self.round_active = False
            return True
        return False


def append_jsonl(output_path: Path, state: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(state, ensure_ascii=False))
        f.write("\n")
        f.flush()


def resolve_token(args: argparse.Namespace) -> str:
    if args.token:
        return args.token.strip()
    for env_key in ("DATS_TOKEN", "DATS_TEST_TOKEN", "DATS_PROD_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    raise SystemExit("Не задан токен: укажите --token или DATS_TOKEN")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Snake3D Bot (DatsNewWay)")
    parser.add_argument(
        "--host",
        default=os.environ.get("ARENA_HOST", "https://games.datsteam.dev"),
        help="Базовый URL сервера (по умолчанию https://games.datsteam.dev)",
    )
    parser.add_argument("--token", default="", help="Значение X-Auth-Token")
    parser.add_argument(
        "--output",
        default="tmp/bot_output.jsonl",
        help="Путь к JSONL-файлу для live записи состояний (по умолчанию tmp/bot_output.jsonl)",
    )
    parser.add_argument(
        "--max-rps",
        type=float,
        default=2.5,
        help="Максимум HTTP-запросов в секунду (по умолчанию 2.5)",
    )
    parser.add_argument(
        "--collect-suspicious",
        action="store_true",
        help="Собирать фиолетовые (suspicious) мандарины, если они рядом",
    )
    parser.add_argument(
        "--suspicious-radius",
        type=int,
        default=12,
        help="Радиус сбора фиолетовых мандаринов при --collect-suspicious (по умолчанию 12)",
    )
    parser.add_argument(
        "--split-rounds",
        action="store_true",
        help="Автоматически переключать файл записи с префиксом rN_ при смене раунда",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Выполнить один игровой цикл и завершиться",
    )
    return parser.parse_args(argv)


def run_bot(args: argparse.Namespace) -> None:
    token = resolve_token(args)
    client = Snake3DClient(args.host, token)
    limiter = RateLimiter(max_rps=args.max_rps)
    base_output = Path(args.output)
    round_mgr = RoundManager(base_output)
    last_logged_turn: int | None = None
    prev_targets: dict[str, Vec3] = {}
    predicted_cmds: list[dict[str, Any]] = []
    susp_radius = args.suspicious_radius if args.collect_suspicious else 0
    susp_tracker = SuspiciousTracker()

    print(
        f"[Snake3D Bot] host={args.host} output={round_mgr.current_path} "
        f"max_rps={args.max_rps} susp_radius={susp_radius}",
        flush=True,
    )

    while True:
        try:
            # 1. Отправляем заранее подготовленные команды в самом начале тика (1-й запрос)
            limiter.acquire()
            state, srv_limit = client.move(predicted_cmds)
            if srv_limit is not None:
                limiter.update_from_server_limit(srv_limit)

            if round_mgr.on_state(state):
                if not args.split_rounds:
                    round_mgr.current_path = base_output
                prev_targets.clear()
                predicted_cmds.clear()
                last_logged_turn = None
                susp_tracker = SuspiciousTracker()
                print(
                    f"[ROUND #{round_mgr.round_num} START] Новый раунд -> {round_mgr.current_path}",
                    flush=True,
                )

            susp_tracker.update(state)

            turn = state.get("turn")
            remain_ms = int(state.get("tickRemainMs") or 0)

            # Если попали в самый конец тика — сначала дождёмся нового тика с пустым прогнозом
            if not args.once and remain_ms < 180:
                if isinstance(turn, int) and turn != last_logged_turn:
                    append_jsonl(round_mgr.current_path, state)
                    last_logged_turn = turn
                time.sleep(max(0.03, (remain_ms + 30) / 1000.0))
                continue

            # 2. Уточняем 3D-пути по свежему состоянию этого тика
            t0 = time.monotonic()
            refined_cmds, bot_paths = plan_moves_with_paths(
                state, prev_targets, collect_suspicious_radius=susp_radius
            )
            calc_ms = (time.monotonic() - t0) * 1000.0

            if isinstance(turn, int) and turn != last_logged_turn:
                state_for_log = dict(state)
                state_for_log["bot_paths"] = bot_paths
                append_jsonl(round_mgr.current_path, state_for_log)
                last_logged_turn = turn

            active_cmds = predicted_cmds
            if refined_cmds and refined_cmds != predicted_cmds and (remain_ms - calc_ms) > 160:
                limiter.acquire()
                after_state, _ = client.move(refined_cmds)
                remain_ms = int(after_state.get("tickRemainMs") or remain_ms)
                errs = after_state.get("errors") or []
                active_cmds = refined_cmds
            else:
                errs = state.get("errors") or []

            # 3. Заранее считаем команды на следующий тик, пока ждём окончания текущего
            predicted_state = predict_next_state(state, active_cmds)
            predicted_cmds, _ = plan_moves_with_paths(
                predicted_state, prev_targets, collect_suspicious_radius=susp_radius
            )

            snakes = state.get("snakes") or []
            alive = sum(1 for s in snakes if s.get("status") == "alive")
            pts = state.get("points", 0)
            susp_info = ""
            if args.collect_suspicious or susp_tracker.count > 0:
                tsign = "+" if susp_tracker.total_delta >= 0 else ""
                susp_info = f" susp={susp_tracker.count}({tsign}{susp_tracker.total_delta})"
            print(
                f"turn={turn} pts={pts} alive={alive}/{len(snakes)} "
                f"cmds={len(active_cmds)} calc={calc_ms:.1f}ms remain={remain_ms}ms{susp_info}"
                + (f" errors={errs}" if errs else ""),
                flush=True,
            )

            if args.once:
                return

            # 4. Спим до начала следующего тика
            sleep_sec = max(0.03, (remain_ms + 30) / 1000.0)
            time.sleep(sleep_sec)

        except Exception as exc:  # noqa: BLE001
            err_str = str(exc)
            print(f"[Error] {err_str}", file=sys.stderr, flush=True)
            if round_mgr.on_round_ended_error(err_str):
                prev_targets.clear()
                predicted_cmds.clear()
                last_logged_turn = None
                print(
                    f"[ROUND #{round_mgr.round_num} END] Раунд завершён, ждём новый раунд...",
                    flush=True,
                )
                if args.once:
                    return
                time.sleep(2.0)
                continue
            if args.once:
                return
            time.sleep(0.35 if "HTTP 429" in err_str else 0.25)


if __name__ == "__main__":
    run_bot(parse_args())
