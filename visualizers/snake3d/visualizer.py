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


HTML_PATH = Path(__file__).resolve().parent / "visualizer.html"


def list_jsonl_files(roots: list[Path]) -> list[dict[str, Any]]:
    """Сканирует директории логов и возвращает список .jsonl файлов, отсортированный по свежести."""
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.jsonl"):
            rp = p.resolve()
            if rp in seen or not p.is_file():
                continue
            seen.add(rp)
            st = p.stat()
            try:
                rel = str(p.relative_to(Path.cwd()))
            except ValueError:
                rel = str(p)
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


def make_handler(scan_roots: list[Path]) -> type[BaseHTTPRequestHandler]:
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
                self._send_json(HTTPStatus.OK, {"files": list_jsonl_files(scan_roots)})
                return

            if parsed.path == "/api/frame":
                qs = urllib.parse.parse_qs(parsed.query)
                file_arg = qs.get("file", [""])[0]
                index = int(qs.get("index", ["-1"])[0])
                if not file_arg:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "file parameter required"})
                    return
                target = Path(file_arg).resolve()
                allowed = any(
                    target == r.resolve() or r.resolve() in target.parents for r in scan_roots if r.exists()
                )
                if not allowed:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied outside log roots"})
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
    parser.add_argument("--samples-dir", default="")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    # Совместимость с общими флагами dashboard/bot
    parser.add_argument("--host", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--team-name", default="")
    args, _ = parser.parse_known_args()

    roots = [Path(args.logs_dir)]
    if args.samples_dir:
        roots.append(Path(args.samples_dir))
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(roots))
    print(f"[Snake3D Visualizer] listening on http://{args.bind}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
