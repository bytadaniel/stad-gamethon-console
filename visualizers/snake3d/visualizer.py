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


HTML_PATH = Path(__file__).resolve().parent / "visualizer.html"


def list_jsonl_files(logs_dir: Path) -> list[dict[str, Any]]:
    """Сканирует только директорию логов своего мира (logs/snake3d) и возвращает .jsonl файлы."""
    found: list[dict[str, Any]] = []
    if not logs_dir.exists():
        return found
    base = logs_dir.resolve()
    seen: set[Path] = set()
    for p in base.rglob("*.jsonl"):
        rp = p.resolve()
        if rp in seen or not p.is_file():
            continue
        seen.add(rp)
        st = p.stat()
        try:
            rel = str(rp.relative_to(base))
        except ValueError:
            rel = p.name
        found.append(
            {
                "path": str(rp),
                "label": rel,
                "size_bytes": st.st_size,
                "mtime": st.st_mtime,
            }
        )
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return found


def unwrap_frame(raw_obj: dict[str, Any]) -> dict[str, Any] | None:
    """Приводит строку JSONL (напрямую от бота или из arena-server) к состоянию кадра."""
    if raw_obj.get("type") == "meta":
        return None
    if raw_obj.get("type") == "tick" and isinstance(raw_obj.get("snapshot"), dict):
        snap = raw_obj["snapshot"]
        ws = snap.get("world_state")
        if isinstance(ws, dict):
            frame = dict(ws)
            frame.setdefault("turn", snap.get("tick"))
            return frame
    return raw_obj


def load_frames(file_path: Path) -> list[dict[str, Any]]:
    """Читает все валидные кадры из JSONL-файла."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Log file not found: {file_path}")
    frames: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                frame = unwrap_frame(obj)
                if frame is not None:
                    frames.append(frame)
    return frames


class FrameIndexCache:
    """Индекс байтовых смещений строк JSONL — держит в RAM только смещения, без парсинга всех кадров."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, dict[str, Any]] = {}

    def _scan_from(self, f: Any, offset: int, offsets: list[int]) -> int:
        f.seek(offset)
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                return pos
            if not raw.endswith(b"\n"):
                # Неполная строка, дописываемая ботом прямо сейчас — дочитаем на следующем тике
                return pos
            stripped = raw.strip()
            if not stripped:
                continue
            if b'"type":"meta"' in stripped or b'"type": "meta"' in stripped:
                continue
            offsets.append(pos)

    def get_frame(self, file_path: Path, index: int) -> dict[str, Any]:
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Log file not found: {file_path}")
        st = file_path.stat()
        size, mtime = st.st_size, st.st_mtime

        with self._lock:
            entry = self._entries.get(file_path)
            if entry is None or size < entry["offset"]:
                offsets: list[int] = []
                with file_path.open("rb") as f:
                    new_offset = self._scan_from(f, 0, offsets)
                entry = {
                    "size": size,
                    "mtime": mtime,
                    "offset": new_offset,
                    "offsets": offsets,
                }
                self._entries[file_path] = entry
            elif size > entry["offset"] or mtime != entry["mtime"]:
                offsets = entry["offsets"]
                with file_path.open("rb") as f:
                    new_offset = self._scan_from(f, entry["offset"], offsets)
                entry["size"] = size
                entry["mtime"] = mtime
                entry["offset"] = new_offset
            else:
                offsets = entry["offsets"]

            total = len(offsets)
            if total == 0:
                return {"total_frames": 0, "index": 0, "frame": None}
            idx = total - 1 if index < 0 else max(0, min(index, total - 1))
            target_pos = offsets[idx]

        with file_path.open("rb") as f:
            f.seek(target_pos)
            line = f.readline().decode("utf-8", errors="replace").strip()
        obj = json.loads(line)
        frame = unwrap_frame(obj) if isinstance(obj, dict) else None
        return {"total_frames": total, "index": idx, "frame": frame}


_FRAME_CACHE = FrameIndexCache()


def get_frame_payload(file_path: Path, index: int) -> dict[str, Any]:
    return _FRAME_CACHE.get_frame(file_path, index)


class RoundStandingClient:
    """Кэширующий клиент для получения места и отрывов команды в текущем раунде (/stats + /api/rounds)."""

    def __init__(self, host: str, token: str, team_name: str, cache_sec: float = 5.0) -> None:
        self.host_url = host.strip().rstrip("/")
        parsed = urllib.parse.urlparse(self.host_url)
        self.scheme = parsed.scheme or "https"
        self.netloc = parsed.netloc
        self.base_path = parsed.path.rstrip("/")
        self.token = token.strip()
        self.team_name = team_name.strip()
        self.cache_sec = max(2.0, cache_sec)
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached_stats: dict[str, Any] | None = None
        self._cached_rounds: dict[str, Any] | None = None

    def _get_json(self, path: str) -> Any:
        headers = {"Accept-Encoding": "gzip, deflate", "Connection": "close"}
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
                raise RuntimeError(f"HTTP {resp.status}")
            enc = (resp.getheader("Content-Encoding") or "").lower()
            if "gzip" in enc or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def get_standing(self, file_hint: str = "") -> dict[str, Any]:
        if not self.netloc:
            return {"available": False}
        with self._lock:
            now = time.monotonic()
            if self._cached_stats is None or (now - self._cached_at) >= self.cache_sec:
                try:
                    self._cached_stats = self._get_json("/stats")
                except Exception:
                    pass
                try:
                    self._cached_rounds = self._get_json("/api/rounds")
                except Exception:
                    pass
                self._cached_at = time.monotonic()
            stats_raw = self._cached_stats
            rounds_raw = self._cached_rounds

        if not stats_raw:
            return {"available": False}

        realms_raw = stats_raw.get("realms") or {}
        realms_list = []
        for k, r in realms_raw.items():
            rname = str(r.get("realm") or k)
            players = list(r.get("players") or [])
            players.sort(key=lambda p: float(p.get("score", 0)), reverse=True)
            realms_list.append({"realm": rname, "startedAt": str(r.get("startedAt", "")), "players": players})
        realms_list.sort(key=lambda x: x["startedAt"], reverse=True)

        chosen = None
        if file_hint:
            stem = Path(file_hint).stem.lower()
            chosen = next((rm for rm in realms_list if rm["realm"].lower() in stem), None)
        if chosen is None and realms_list:
            chosen = realms_list[0]

        if chosen is None:
            return {"available": False}

        players = chosen["players"]
        target_lower = self.team_name.lower()
        our_rank = None
        our_score = None
        for idx, p in enumerate(players, start=1):
            if target_lower and str(p.get("player", "")).lower() == target_lower:
                our_rank = idx
                our_score = float(p.get("score", 0))
                break

        leader_score = float(players[0].get("score", 0)) if players else 0.0
        gap_to_leader = round(leader_score - our_score, 1) if our_score is not None else None
        gap_to_above = None
        above_player = None
        if our_rank is not None and our_rank > 1 and our_score is not None:
            above = players[our_rank - 2]
            above_player = str(above.get("player", ""))
            gap_to_above = round(float(above.get("score", 0)) - our_score, 1)

        seconds_to_end = None
        if rounds_raw:
            now_s = str(rounds_raw.get("now", ""))
            now_dt = dt.datetime.fromisoformat(now_s.replace("Z", "+00:00")) if now_s else dt.datetime.now(dt.timezone.utc)
            for rnd in rounds_raw.get("rounds") or []:
                if str(rnd.get("status", "")).lower() == "active":
                    end_s = str(rnd.get("endAt", ""))
                    if end_s:
                        end_dt = dt.datetime.fromisoformat(end_s.replace("Z", "+00:00"))
                        seconds_to_end = max(0, int((end_dt - now_dt).total_seconds()))
                    break

        return {
            "available": True,
            "realm": chosen["realm"],
            "our_rank": our_rank,
            "total_players": len(players),
            "our_score": our_score,
            "leader_score": leader_score,
            "gap_to_leader": gap_to_leader,
            "gap_to_above": gap_to_above,
            "above_player": above_player,
            "seconds_to_end": seconds_to_end,
        }


def make_handler(logs_dir: Path, standing_client: RoundStandingClient | None = None) -> type[BaseHTTPRequestHandler]:
    class VisualizerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, content_type: str, data: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: Any) -> None:
            self._send(
                status,
                "application/json; charset=utf-8",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PATH.read_bytes())
                return

            if parsed.path == "/api/files":
                self._send_json(HTTPStatus.OK, {"files": list_jsonl_files(logs_dir)})
                return

            if parsed.path == "/api/round_standing":
                qs = urllib.parse.parse_qs(parsed.query)
                file_arg = qs.get("file", [""])[0]
                data = standing_client.get_standing(file_arg) if standing_client else {"available": False}
                self._send_json(HTTPStatus.OK, data)
                return

            if parsed.path == "/api/frame":
                qs = urllib.parse.parse_qs(parsed.query)
                file_arg = qs.get("file", [""])[0]
                index = int(qs.get("index", ["-1"])[0])
                if not file_arg:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "file parameter required"})
                    return
                target = Path(file_arg).resolve()
                base = logs_dir.resolve()
                allowed = logs_dir.exists() and (target == base or base in target.parents)
                if not allowed:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied outside logs/snake3d"})
                    return
                try:
                    self._send_json(HTTPStatus.OK, get_frame_payload(target, index))
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return VisualizerHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Snake3D Web Visualizer")
    parser.add_argument("--logs-dir", default="logs/snake3d")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    # Совместимость с общими флагами dashboard/bot
    parser.add_argument("--host", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--team-name", default="")
    args, _ = parser.parse_known_args()

    logs_dir = Path(args.logs_dir)
    standing_client = RoundStandingClient(args.host, args.token, args.team_name) if args.host else None
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(logs_dir, standing_client))
    print(f"[Snake3D Visualizer] listening on http://{args.bind}:{args.port} logs={logs_dir}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
