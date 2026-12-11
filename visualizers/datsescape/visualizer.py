from __future__ import annotations

import argparse
import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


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


class FrameIndexCache:
    """Индекс байтовых смещений строк JSONL."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, dict[str, Any]] = {}

    def _scan_from(self, f: Any, offset: int, offsets: list[int]) -> int:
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
                entry = {"size": size, "mtime": mtime, "offset": new_offset, "offsets": offsets}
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
            if parsed.path == "/api/files":
                self._send_json(HTTPStatus.OK, {"files": list_jsonl_files(logs_dir)})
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
