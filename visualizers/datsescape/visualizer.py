from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

if __package__:
    from .knowledge import MapHistory
else:
    from knowledge import MapHistory


HTML_PATH = Path(__file__).resolve().parent / "visualizer.html"


def list_jsonl_files(logs_dir: Path) -> list[dict[str, Any]]:
    """Сканирует только директорию логов своего мира (logs/datsescape)."""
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
        found.append({"path": str(rp), "label": rel, "size_bytes": st.st_size, "mtime": st.st_mtime})
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return found


def unwrap_frame(raw_obj: dict[str, Any]) -> dict[str, Any] | None:
    if raw_obj.get("type") == "meta":
        return None
    if raw_obj.get("type") == "tick" and isinstance(raw_obj.get("snapshot"), dict):
        snap = raw_obj["snapshot"]
        ws = snap.get("world_state")
        if isinstance(ws, dict):
            frame = dict(ws)
            frame.setdefault("turnNo", snap.get("tick"))
            return frame
    return raw_obj


_BALL_DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


class FrameIndexCache:
    """Индекс байтовых смещений строк JSONL."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, dict[str, Any]] = {}

    def _scan_from(
        self,
        f: Any,
        offset: int,
        offsets: list[int],
        first_seen_cell: dict[tuple[int, int], int],
        first_seen_wall: dict[tuple[int, int], int],
        safe_cells: dict[tuple[int, int], int],
        ball_lanes: dict[tuple[int, int], int],
        static_traps: list[tuple[tuple[int, int], str, int, int]],
        frame_history: list[dict[str, Any]],
        knowledge: MapHistory,
    ) -> int:
        f.seek(offset)
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw or not raw.endswith(b"\n"):
                return pos
            stripped = raw.strip()
            if not stripped:
                continue
            if b'"type":"meta"' in stripped or b'"type": "meta"' in stripped:
                continue
            idx = len(offsets)
            offsets.append(pos)
            mice_map: dict[str, dict[str, Any]] = {}
            evs: list[dict[str, Any]] = []
            move_reasons: dict[str, str] = {}
            enemy_pts: list[list[int]] = []
            turn_no = idx
            frame = None
            try:
                obj = json.loads(stripped.decode("utf-8", errors="replace"))
                frame = unwrap_frame(obj) if isinstance(obj, dict) else None
                if isinstance(frame, dict):
                    turn_no = int(frame.get("turnNo") or idx)
                    for raw_c in frame.get("cells") or ():
                        if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 2:
                            first_seen_cell.setdefault((int(raw_c[0]), int(raw_c[1])), idx)
                    for raw_w in frame.get("walls") or ():
                        if isinstance(raw_w, (list, tuple)) and len(raw_w) >= 2:
                            first_seen_wall.setdefault((int(raw_w[0]), int(raw_w[1])), idx)
                    for m in frame.get("mice") or ():
                        if isinstance(m, dict) and m.get("id") and m.get("position"):
                            p = m["position"]
                            pt = (int(p[0]), int(p[1]))
                            mice_map[str(m["id"])] = {"pos": [pt[0], pt[1]], "hp": int(m.get("hp", 100))}
                            safe_cells.setdefault(pt, idx)
                    for en in frame.get("enemy") or ():
                        if isinstance(en, dict) and en.get("position"):
                            p = en["position"]
                            enemy_pts.append([int(p[0]), int(p[1])])
                    for mv in frame.get("moves") or ():
                        if isinstance(mv, dict) and mv.get("mouseId"):
                            mid = str(mv["mouseId"])
                            rs = str(mv.get("reason", "ok"))
                            move_reasons[mid] = rs
                            if rs in ("trap", "teleport") and isinstance(mv.get("position"), list):
                                mp = mv["position"]
                                static_traps.append(((int(mp[0]), int(mp[1])), rs, idx, turn_no))
                    for ev in frame.get("trapEvents") or ():
                        if isinstance(ev, dict):
                            evs.append({"turn": turn_no, **ev})
                            ttype = str(ev.get("type", "trap")).lower()
                            ep = ev.get("position")
                            if ttype != "ball" and isinstance(ep, list) and len(ep) >= 2:
                                static_traps.append(((int(ep[0]), int(ep[1])), ttype, idx, turn_no))
                    for tr in frame.get("traps") or ():
                        if isinstance(tr, dict):
                            tp = tr.get("position")
                            dv = _BALL_DIRS.get(str(tr.get("facing", "")).lower())
                            if isinstance(tp, list) and len(tp) >= 2:
                                bpt = (int(tp[0]), int(tp[1]))
                                ball_lanes.setdefault(bpt, idx)
                                if dv is not None:
                                    for sgn in (1, -1):
                                        for step in range(1, 18):
                                            c = (bpt[0] + dv[0] * sgn * step, bpt[1] + dv[1] * sgn * step)
                                            if c in first_seen_wall:
                                                break
                                            ball_lanes.setdefault(c, idx)
            except Exception:
                pass
            knowledge.observe(frame if isinstance(frame,dict) else {},idx)
            frame_history.append({
                "turn": turn_no,
                "mice": mice_map,
                "events": evs,
                "moves": move_reasons,
                "enemies": enemy_pts,
            })

    @staticmethod
    def _classify_damage_reason(
        mid: str,
        pos: list[int] | None,
        rec: dict[str, Any],
        prev_rec: dict[str, Any] | None,
    ) -> str:
        for ev in rec.get("events") or ():
            if str(ev.get("mouseId", "")) == mid:
                ttype = str(ev.get("type", "trap"))
                return f"trap:{ttype}"
        mv_r = (rec.get("moves") or {}).get(mid, "")
        if mv_r in ("trap", "teleport", "spawn"):
            return mv_r
        if pos is not None and prev_rec is not None:
            for ep in prev_rec.get("enemies") or ():
                if abs(ep[0] - pos[0]) + abs(ep[1] - pos[1]) <= 12:
                    return "enemy dash"
            for ep in rec.get("enemies") or ():
                if abs(ep[0] - pos[0]) + abs(ep[1] - pos[1]) <= 12:
                    return "enemy dash"
        return "trap / combat"

    @staticmethod
    def _build_overlay_context(frame_history: list[dict[str, Any]], idx: int) -> dict[str, Any]:
        if not frame_history or idx < 0 or idx >= len(frame_history):
            return {
                "trails": {},
                "dead_mice": [],
                "prev_mice": {},
                "recent_events": [],
                "hp_events": {},
                "expedition_total": 0,
            }

        # Находим начало текущего похода (пустой кадр 0 мышей или массовый телепорт-респавн)
        exp_start = idx
        for k in range(idx, 0, -1):
            cur_m = frame_history[k]["mice"]
            prev_m = frame_history[k - 1]["mice"]
            if not cur_m or (not prev_m and cur_m):
                exp_start = k
                break
            common = set(cur_m) & set(prev_m)
            if common:
                min_jump = min(
                    abs(cur_m[mid]["pos"][0] - prev_m[mid]["pos"][0])
                    + abs(cur_m[mid]["pos"][1] - prev_m[mid]["pos"][1])
                    for mid in common
                )
                if min_jump > 30:
                    exp_start = k
                    break
            exp_start = k - 1

        # Пройденные хвосты (последние 30 позиций для каждой живой мыши)
        cur_mice = frame_history[idx]["mice"]
        trails: dict[str, list[list[int]]] = {}
        start_trail = max(exp_start, idx - 29)
        for mid, cur_info in cur_mice.items():
            cur_p = cur_info["pos"]
            pts: list[list[int]] = []
            prev_p = cur_p
            for k in range(idx, start_trail - 1, -1):
                minfo = frame_history[k]["mice"].get(mid)
                if minfo is None:
                    break
                p = minfo["pos"]
                if abs(p[0] - prev_p[0]) + abs(p[1] - prev_p[1]) > 20:
                    break
                pts.append(p)
                prev_p = p
            pts.reverse()
            trails[mid] = pts

        # Отслеживаем потери HP, причины смертей и события в пределах текущего похода
        seen_in_exp: dict[str, tuple[list[int], int, int]] = {}
        hp_events: dict[str, list[dict[str, Any]]] = {}
        death_reasons: dict[str, str] = {}
        recent_events: list[dict[str, Any]] = []

        for k in range(exp_start, idx + 1):
            rec = frame_history[k]
            prev_rec = frame_history[k - 1] if k > exp_start else None
            t = rec["turn"]
            prev_mice_map = prev_rec["mice"] if prev_rec else {}

            for mid, minfo in rec["mice"].items():
                p = minfo["pos"]
                hp = minfo["hp"]
                seen_in_exp[mid] = (p, t, hp)
                if mid in prev_mice_map:
                    prev_hp = prev_mice_map[mid]["hp"]
                    if hp < prev_hp:
                        reason = FrameIndexCache._classify_damage_reason(mid, p, rec, prev_rec)
                        hp_events.setdefault(mid, []).append(
                            {"turn": t, "delta": hp - prev_hp, "hp": hp, "reason": reason}
                        )

            # Если мышь исчезла именно на кадре k — определяем причину гибели
            for mid, pinfo in prev_mice_map.items():
                if mid not in rec["mice"]:
                    death_reasons[mid] = FrameIndexCache._classify_damage_reason(
                        mid, pinfo["pos"], rec, prev_rec
                    )

            if rec["events"]:
                recent_events.extend(rec["events"])

        dead_mice = [
            {
                "id": mid,
                "position": last_p,
                "death_turn": last_t,
                "last_hp": last_hp,
                "death_reason": death_reasons.get(mid, "unknown"),
            }
            for mid, (last_p, last_t, last_hp) in seen_in_exp.items()
            if mid not in cur_mice
        ]
        prev_mice = {mid: info["pos"] for mid, info in frame_history[idx - 1]["mice"].items()} if idx > exp_start else {}
        return {
            "trails": trails,
            "dead_mice": dead_mice,
            "prev_mice": prev_mice,
            "recent_events": recent_events[-10:],
            "hp_events": {mid: evs[-4:] for mid, evs in hp_events.items()},
            "expedition_total": len(seen_in_exp),
        }

    def get_frame(self, file_path: Path, index: int) -> dict[str, Any]:
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Log file not found: {file_path}")
        st = file_path.stat()
        size, mtime = st.st_size, st.st_mtime
        with self._lock:
            entry = self._entries.get(file_path)
            if entry is None or size < entry["offset"]:
                offsets: list[int] = []
                first_seen_cell: dict[tuple[int, int], int] = {}
                first_seen_wall: dict[tuple[int, int], int] = {}
                safe_cells: dict[tuple[int, int], int] = {}
                ball_lanes: dict[tuple[int, int], int] = {}
                static_traps: list[tuple[tuple[int, int], str, int, int]] = []
                frame_history: list[dict[str, Any]] = []
                knowledge = MapHistory()
                with file_path.open("rb") as f:
                    new_offset = self._scan_from(
                        f, 0, offsets, first_seen_cell, first_seen_wall, safe_cells, ball_lanes, static_traps, frame_history, knowledge
                    )
                entry = {
                    "size": size,
                    "mtime": mtime,
                    "offset": new_offset,
                    "offsets": offsets,
                    "first_seen_cell": first_seen_cell,
                    "first_seen_wall": first_seen_wall,
                    "safe_cells": safe_cells,
                    "ball_lanes": ball_lanes,
                    "static_traps": static_traps,
                    "frame_history": frame_history,
                    "knowledge": knowledge,
                }
                self._entries[file_path] = entry
            elif size > entry["offset"] or mtime != entry["mtime"]:
                offsets = entry["offsets"]
                first_seen_cell = entry["first_seen_cell"]
                first_seen_wall = entry["first_seen_wall"]
                safe_cells = entry["safe_cells"]
                ball_lanes = entry["ball_lanes"]
                static_traps = entry["static_traps"]
                frame_history = entry["frame_history"]
                with file_path.open("rb") as f:
                    new_offset = self._scan_from(
                        f,
                        entry["offset"],
                        offsets,
                        first_seen_cell,
                        first_seen_wall,
                        safe_cells,
                        ball_lanes,
                        static_traps,
                        frame_history,
                        entry['knowledge'],
                    )
                entry["size"] = size
                entry["mtime"] = mtime
                entry["offset"] = new_offset
            else:
                offsets = entry["offsets"]
                first_seen_cell = entry["first_seen_cell"]
                first_seen_wall = entry["first_seen_wall"]
                safe_cells = entry["safe_cells"]
                ball_lanes = entry["ball_lanes"]
                static_traps = entry["static_traps"]
                frame_history = entry["frame_history"]

            total = len(offsets)
            if total == 0:
                return {"total_frames": 0, "index": 0, "frame": None}
            idx = total - 1 if index < 0 else max(0, min(index, total - 1))
            target_pos = offsets[idx]
            cur_turn = frame_history[idx]["turn"]
            explored_cells = [list(k) for k, fi in first_seen_cell.items() if fi <= idx]
            explored_walls = [list(k) for k, fi in first_seen_wall.items() if fi <= idx]
            verified_safe = [list(k) for k, fi in safe_cells.items() if fi <= idx]
            known_ball_lanes = [list(k) for k, fi in ball_lanes.items() if fi <= idx]
            traps_map: dict[tuple[int, int], tuple[str, int]] = {}
            for pt, ttype, fi, tturn in static_traps:
                if fi <= idx:
                    traps_map[pt] = (ttype, tturn)
            known_static_traps = [
                {"position": list(pt), "type": ttype, "active": (cur_turn >= tturn + 6)}
                for pt, (ttype, tturn) in traps_map.items()
            ]
            overlay = self._build_overlay_context(frame_history, idx)

        with file_path.open("rb") as f:
            f.seek(target_pos)
            line = f.readline().decode("utf-8", errors="replace").strip()
        obj = json.loads(line)
        frame = unwrap_frame(obj) if isinstance(obj, dict) else None
        if isinstance(frame, dict):
            frame["explored_cells"] = explored_cells
            frame["explored_walls"] = explored_walls
            frame["verified_safe"] = verified_safe
            frame["ball_lanes"] = known_ball_lanes
            frame["known_static_traps"] = known_static_traps
            frame.update(overlay)
            with self._lock:
                frame.update(entry['knowledge'].view(idx,frame.get('size')))
        return {"total_frames": total, "index": idx, "frame": frame}


_FRAME_CACHE = FrameIndexCache()


def make_handler(logs_dir: Path) -> type[BaseHTTPRequestHandler]:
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
            if parsed.path == "/motion.js":
                self._send(HTTPStatus.OK, "text/javascript; charset=utf-8", HTML_PATH.with_name("motion.js").read_bytes())
                return
            if parsed.path == "/api/files":
                self._send_json(HTTPStatus.OK, {"files": list_jsonl_files(logs_dir)})
                return
            if parsed.path == "/api/download":
                file_arg = urllib.parse.parse_qs(parsed.query).get("file", [""])[0]
                if not file_arg:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "file parameter required"})
                    return
                target = Path(file_arg).resolve()
                if not target.is_relative_to(logs_dir.resolve()) or target.suffix != ".jsonl":
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied"})
                    return
                try:
                    source = target.open("rb")
                except (FileNotFoundError, IsADirectoryError):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Log file not found"})
                    return
                with source:
                    remaining = os.fstat(source.fileno()).st_size
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/x-ndjson")
                    filename = urllib.parse.quote(target.name, safe="")
                    self.send_header("Content-Disposition", f"attachment; filename=recording.jsonl; filename*=UTF-8''{filename}")
                    self.send_header("Content-Length", str(remaining))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while remaining:
                            chunk = source.read(min(65536, remaining))
                            if not chunk:
                                self.close_connection = True
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        self.close_connection = True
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
                if not (logs_dir.exists() and (target == base or base in target.parents)):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied outside logs/datsescape"})
                    return
                try:
                    self._send_json(HTTPStatus.OK, _FRAME_CACHE.get_frame(target, index))
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return VisualizerHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="DatsEscape 2D Web Visualizer")
    parser.add_argument("--logs-dir", default="logs/datsescape")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--host", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--team-name", default="")
    args, _ = parser.parse_known_args()

    logs_dir = Path(args.logs_dir)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(logs_dir))
    print(f"[DatsEscape Visualizer] listening on http://{args.bind}:{args.port} logs={logs_dir}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
