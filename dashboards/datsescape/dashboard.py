from __future__ import annotations

import argparse
import datetime as dt
import gzip
import http.client
import json
import os
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


HTML_PATH = Path(__file__).resolve().parent / "dashboard.html"


def parse_iso_utc(raw: str | None) -> dt.datetime | None:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return None


def analyze_rounds(rounds_resp: dict[str, Any]) -> dict[str, Any]:
    """Вычисляет текущий раунд, следующий раунд и таймеры до окончания/старта."""
    now_dt = parse_iso_utc(rounds_resp.get("now")) or dt.datetime.now(dt.timezone.utc)
    rounds = list(rounds_resp.get("rounds") or [])
    active_round: dict[str, Any] | None = None
    next_round: dict[str, Any] | None = None
    next_start_dt: dt.datetime | None = None

    enriched: list[dict[str, Any]] = []
    for r in rounds:
        st_dt = parse_iso_utc(r.get("startAt"))
        en_dt = parse_iso_utc(r.get("endAt"))
        status = str(r.get("status", ""))
        is_active = status.lower() == "active" or (
            st_dt is not None and en_dt is not None and st_dt <= now_dt <= en_dt
        )
        rem_end = int((en_dt - now_dt).total_seconds()) if (is_active and en_dt) else None
        rem_start = int((st_dt - now_dt).total_seconds()) if (st_dt and st_dt > now_dt) else None
        elapsed_sec = int((now_dt - st_dt).total_seconds()) if (is_active and st_dt) else None
        total_sec = int((en_dt - st_dt).total_seconds()) if (st_dt and en_dt) else int(r.get("duration", 0) or 0)
        item = {
            "name": r.get("name", ""),
            "status": status,
            "startAt": r.get("startAt", ""),
            "endAt": r.get("endAt", ""),
            "duration": r.get("duration", 0),
            "repeat": r.get("repeat", 0),
            "is_active": is_active,
            "seconds_to_end": rem_end,
            "seconds_to_start": rem_start,
            "elapsed_sec": elapsed_sec,
            "total_sec": total_sec,
        }
        enriched.append(item)
        if is_active and active_round is None:
            active_round = item
        if st_dt is not None and st_dt > now_dt:
            if next_start_dt is None or st_dt < next_start_dt:
                next_start_dt = st_dt
                next_round = item

    return {
        "event_id": rounds_resp.get("eventId", ""),
        "server_now": now_dt.isoformat(),
        "active_round": active_round,
        "next_round": next_round,
        "rounds": enriched,
    }


def analyze_stats(stats_resp: dict[str, Any], team_name: str = "") -> dict[str, Any]:
    """Сортирует таблицу лидеров, находит позицию команды и активные реалмы."""
    total_players = list((stats_resp.get("total") or {}).get("players") or [])
    total_players.sort(key=lambda p: float(p.get("score", 0)), reverse=True)

    leaderboard: list[dict[str, Any]] = []
    our_entry: dict[str, Any] | None = None
    target_lower = team_name.strip().lower()
    for idx, p in enumerate(total_players, start=1):
        name = str(p.get("player", ""))
        is_us = bool(target_lower and name.lower() == target_lower)
        entry = {
            "rank": idx,
            "player": name,
            "score": p.get("score", 0),
            "attempt": p.get("attempt", 0),
            "counters": p.get("counters") or {},
            "endedAt": p.get("endedAt", ""),
            "is_us": is_us,
        }
        leaderboard.append(entry)
        if is_us and our_entry is None:
            our_entry = entry

    realms_raw = stats_resp.get("realms") or {}
    realms_out: list[dict[str, Any]] = []
    for key, r in realms_raw.items():
        players = list(r.get("players") or [])
        players.sort(key=lambda p: float(p.get("score", 0)), reverse=True)
        realm_players = [
            {
                "rank": i,
                "player": p.get("player", ""),
                "score": p.get("score", 0),
                "attempt": p.get("attempt", 0),
                "counters": p.get("counters") or {},
                "is_us": bool(target_lower and str(p.get("player", "")).lower() == target_lower),
            }
            for i, p in enumerate(players, start=1)
        ]
        our_realm = next((rp for rp in realm_players if rp["is_us"]), None)
        rm_leader = float(realm_players[0]["score"]) if realm_players else 0.0
        rm_gap_leader = None
        rm_gap_above = None
        rm_above = None
        if our_realm is not None:
            rm_gap_leader = round(rm_leader - float(our_realm["score"]), 1)
            idx_rm = our_realm["rank"] - 1
            if idx_rm > 0:
                ab = realm_players[idx_rm - 1]
                rm_above = ab["player"]
                rm_gap_above = round(float(ab["score"]) - float(our_realm["score"]), 1)
        realms_out.append(
            {
                "realm": r.get("realm") or key,
                "game": r.get("game", ""),
                "startedAt": r.get("startedAt", ""),
                "our_entry": our_realm,
                "players_count": len(realm_players),
                "leader_score": rm_leader,
                "gap_to_leader": rm_gap_leader,
                "gap_to_above": rm_gap_above,
                "above_player": rm_above,
                "players": realm_players,
            }
        )
    realms_out.sort(key=lambda x: str(x.get("startedAt", "")), reverse=True)

    achieves = list(stats_resp.get("achieves") or [])
    achieves.sort(key=lambda a: str(a.get("createdAt", "")), reverse=True)

    leader_score = float(leaderboard[0]["score"]) if leaderboard else 0.0
    gap_to_leader = None
    gap_to_above = None
    above_player = None
    if our_entry is not None:
        gap_to_leader = round(leader_score - float(our_entry["score"]), 1)
        idx_us = our_entry["rank"] - 1
        if idx_us > 0:
            above = leaderboard[idx_us - 1]
            above_player = above["player"]
            gap_to_above = round(float(above["score"]) - float(our_entry["score"]), 1)

    return {
        "our_total": our_entry,
        "leader_score": leader_score,
        "gap_to_leader": gap_to_leader,
        "gap_to_above": gap_to_above,
        "above_player": above_player,
        "total_players_count": len(leaderboard),
        "leaderboard": leaderboard[:100],
        "realms": realms_out[:10],
        "achieves": [
            {
                **a,
                "is_us": bool(target_lower and str(a.get("player", "")).lower() == target_lower),
            }
            for a in achieves[:30]
        ],
    }


class DatsEscapeApiReader:
    """Кэширующий клиент для чтения /api/rounds, /stats и /api/logs."""

    def __init__(self, host: str, token: str, team_name: str = "", cache_sec: float = 5.0) -> None:
        parsed = urllib.parse.urlparse(host.strip())
        self.host_url = host.strip().rstrip("/")
        self.scheme = parsed.scheme or "https"
        self.netloc = parsed.netloc
        self.base_path = parsed.path.rstrip("/")
        self.token = token.strip()
        self.team_name = team_name.strip()
        self.cache_sec = max(1.0, cache_sec)
        self._lock = threading.Lock()
        self._cached_at: float = 0.0
        self._cached_payload: dict[str, Any] | None = None

    def _get_json(self, path: str) -> Any:
        headers = {
            "Accept-Encoding": "gzip, deflate",
            "Connection": "close",
        }
        if self.token:
            headers["X-Auth-Token"] = self.token
        conn = (
            http.client.HTTPSConnection(self.netloc, timeout=5.0)
            if self.scheme == "https"
            else http.client.HTTPConnection(self.netloc, timeout=5.0)
        )
        try:
            conn.request("GET", f"{self.base_path}{path}", headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status >= 400:
                msg = raw.decode("utf-8", errors="replace")[:250]
                raise RuntimeError(f"HTTP {resp.status}: {msg}")
            encoding = (resp.getheader("Content-Encoding") or "").lower()
            if "gzip" in encoding or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def get_overview(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if not force and self._cached_payload is not None and (now - self._cached_at) < self.cache_sec:
                return self._cached_payload

        errors: dict[str, str] = {}
        rounds_info: dict[str, Any] = {
            "event_id": "",
            "server_now": "",
            "active_round": None,
            "next_round": None,
            "rounds": [],
        }
        stats_info: dict[str, Any] = {
            "our_total": None,
            "total_players_count": 0,
            "leaderboard": [],
            "realms": [],
            "achieves": [],
        }
        logs: list[dict[str, Any]] = []

        try:
            rounds_raw = self._get_json("/api/rounds")
            rounds_info = analyze_rounds(rounds_raw)
        except Exception as exc:
            errors["rounds"] = str(exc)

        try:
            stats_raw = self._get_json("/stats")
            stats_info = analyze_stats(stats_raw, self.team_name)
        except Exception as exc:
            errors["stats"] = str(exc)

        logs_note = ""
        try:
            logs_raw = self._get_json("/api/logs")
            if isinstance(logs_raw, list):
                logs = logs_raw[-50:]
        except Exception as exc:
            msg = str(exc)
            if "not registered in the game" in msg or '"code":3' in msg:
                logs_note = "Not registered in active round"
            else:
                errors["logs"] = msg

        payload = {
            "host_url": self.host_url,
            "team_name": self.team_name,
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "errors": errors,
            "rounds": rounds_info,
            "stats": stats_info,
            "logs": logs,
            "logs_note": logs_note,
        }
        with self._lock:
            self._cached_payload = payload
            self._cached_at = time.monotonic()
        return payload


def make_handler(reader: DatsEscapeApiReader) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PATH.read_bytes())
                return
            if parsed.path == "/api/overview":
                qs = urllib.parse.parse_qs(parsed.query)
                force = qs.get("force", ["0"])[0] == "1"
                body = json.dumps(reader.get_overview(force=force), ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
                return
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"Not found"}')

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="DatsEscape Game Dashboard")
    parser.add_argument("--host", default=os.environ.get("ARENA_HOST", "https://games.datsteam.dev"))
    parser.add_argument("--token", default=os.environ.get("DATS_TOKEN", ""))
    parser.add_argument("--team-name", default=os.environ.get("TEAM_NAME", ""))
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--cache-sec", type=float, default=5.0)
    args = parser.parse_args()

    reader = DatsEscapeApiReader(args.host, args.token, args.team_name, args.cache_sec)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(reader))
    print(f"[DatsEscape Dashboard] listening on http://{args.bind}:{args.port} host={args.host}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
