from __future__ import annotations

import argparse
import datetime as dt
import gzip
import http.client
import json
import os
import signal
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any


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
    """Вычисляет активный раунд, следующий раунд и таймеры по /api/rounds."""
    now_dt = parse_iso_utc(rounds_resp.get("now")) or dt.datetime.now(dt.timezone.utc)
    rounds = list(rounds_resp.get("rounds") or [])
    active_round: dict[str, Any] | None = None
    next_round: dict[str, Any] | None = None
    next_start_dt: dt.datetime | None = None

    for r in rounds:
        st_dt = parse_iso_utc(r.get("startAt"))
        en_dt = parse_iso_utc(r.get("endAt"))
        status = str(r.get("status", ""))
        is_active = status.lower() == "active" or (
            st_dt is not None and en_dt is not None and st_dt <= now_dt <= en_dt
        )
        rem_end = int((en_dt - now_dt).total_seconds()) if (is_active and en_dt) else None
        rem_start = int((st_dt - now_dt).total_seconds()) if (st_dt and st_dt > now_dt) else None
        item = {
            "name": r.get("name", ""),
            "status": status,
            "is_active": is_active,
            "seconds_to_end": rem_end,
            "seconds_to_start": rem_start,
        }
        if is_active and active_round is None:
            active_round = item
        if st_dt is not None and st_dt > now_dt:
            if next_start_dt is None or st_dt < next_start_dt:
                next_start_dt = st_dt
                next_round = item

    return {"active_round": active_round, "next_round": next_round}


def _safe_round_filename(round_name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in round_name.strip())
    return cleaned.strip("_") or "round"


def decide_scheduler_action(
    rounds_info: dict[str, Any],
    target_image: dict[str, Any],
    prewarm_sec: int = 5,
    cooldown_sec: int = 5,
) -> tuple[str, str, str]:
    """Определяет действие планировщика: start, rotate, stop или noop."""
    active = rounds_info.get("active_round")
    nxt = rounds_info.get("next_round")
    desired_round: str | None = None

    if active is not None:
        rem_end = active.get("seconds_to_end")
        if rem_end is None or rem_end > -cooldown_sec:
            desired_round = str(active.get("name") or "active")
    elif nxt is not None:
        rem_start = nxt.get("seconds_to_start")
        if rem_start is not None and rem_start <= prewarm_sec:
            desired_round = str(nxt.get("name") or "next")

    status = str(target_image.get("status", "stopped"))
    is_running = status in ("running", "starting", "restarting")
    cur_round = str(target_image.get("round_id", "")).strip()
    log_dir = str(target_image.get("log_dir", "")).strip() or (
        f"logs/{target_image.get('world_slug', 'datsescape')}/{target_image.get('log_name') or target_image.get('name', 'bot')}"
    )

    if desired_round is None:
        if is_running:
            return ("stop", "", "")
        return ("noop", "", "")

    log_file = f"{log_dir}/{_safe_round_filename(desired_round)}.jsonl"
    if not is_running:
        return ("start", desired_round, log_file)
    if cur_round != desired_round:
        return ("rotate", desired_round, log_file)
    return ("noop", desired_round, log_file)


class HttpJsonClient:
    def __init__(self, base_url: str, token: str = "", *, console_token: str = "") -> None:
        parsed = urllib.parse.urlparse(base_url.strip())
        self.scheme = parsed.scheme or "http"
        self.netloc = parsed.netloc
        self.base_path = parsed.path.rstrip("/")
        self.token = token.strip()
        self.console_token = console_token

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        headers: dict[str, str] = {"Accept-Encoding": "gzip, deflate", "Connection": "close"}
        if self.token:
            headers["X-Auth-Token"] = self.token
        if self.console_token:
            headers["Authorization"] = f"Bearer {self.console_token}"
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        conn = (
            http.client.HTTPSConnection(self.netloc, timeout=5.0)
            if self.scheme == "https"
            else http.client.HTTPConnection(self.netloc, timeout=5.0)
        )
        try:
            conn.request(method, f"{self.base_path}{path}", body=raw_body, headers=headers)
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


def run_step(
    game_client: HttpJsonClient,
    console_client: HttpJsonClient,
    target_image_id: str,
    prewarm_sec: int,
    cooldown_sec: int,
) -> float:
    try:
        rounds_raw = game_client.request("GET", "/api/rounds")
    except Exception as exc:
        raise RuntimeError(f"game API ({game_client.netloc}): {exc}") from exc
    rounds_info = analyze_rounds(rounds_raw)

    try:
        imgs_resp = console_client.request("GET", "/api/images")
    except Exception as exc:
        raise RuntimeError(f"console API ({console_client.netloc}): {exc}") from exc
    target = next((i for i in imgs_resp.get("images", []) if i["id"] == target_image_id), None)
    if target is None:
        raise RuntimeError(f"Target image {target_image_id} not found in console")

    action, round_name, log_file = decide_scheduler_action(
        rounds_info, target, prewarm_sec=prewarm_sec, cooldown_sec=cooldown_sec
    )
    if action == "stop":
        print(f"[Scheduler] Round finished -> stopping {target['name']} ({target_image_id})", flush=True)
        console_client.request("POST", f"/api/images/{target_image_id}/stop", {})
    elif action == "start":
        print(
            f"[Scheduler] Starting {target['name']} for round='{round_name}' log='{log_file}'",
            flush=True,
        )
        console_client.request(
            "POST",
            f"/api/images/{target_image_id}/start",
            {"round_id": round_name, "log_file": log_file},
        )
    elif action == "rotate":
        print(
            f"[Scheduler] Rotating {target['name']} to round='{round_name}' log='{log_file}'",
            flush=True,
        )
        console_client.request("POST", f"/api/images/{target_image_id}/stop", {})
        console_client.request(
            "POST",
            f"/api/images/{target_image_id}/start",
            {"round_id": round_name, "log_file": log_file},
        )

    # Адаптивный интервал опроса: чаще перед сменой раунда
    ar = rounds_info.get("active_round")
    nr = rounds_info.get("next_round")
    soon = []
    if ar and ar.get("seconds_to_end") is not None:
        soon.append(max(0, int(ar["seconds_to_end"])))
    if nr and nr.get("seconds_to_start") is not None:
        soon.append(max(0, int(nr["seconds_to_start"])))
    if soon and min(soon) <= 30:
        return 3.0
    return 15.0


def main() -> None:
    parser = argparse.ArgumentParser(description="DatsEscape Round Scheduler")
    parser.add_argument("--host", default=os.environ.get("ARENA_HOST", "https://games.datsteam.dev"))
    parser.add_argument("--token", default=os.environ.get("DATS_TOKEN", ""))
    parser.add_argument(
        "--console-url",
        default=os.environ.get("BOT_CONSOLE_INTERNAL_URL", "http://127.0.0.1:8090"),
    )
    parser.add_argument("--target-image-id", default=os.environ.get("TARGET_IMAGE_ID", ""))
    parser.add_argument("--prewarm-sec", type=int, default=5)
    parser.add_argument("--cooldown-sec", type=int, default=5)
    parser.add_argument("--poll-sec", type=float, default=15.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if not args.target_image_id:
        print("[Scheduler] ERROR: --target-image-id is required", file=sys.stderr, flush=True)
        sys.exit(2)

    running = True

    def _stop(*_: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    game_client = HttpJsonClient(args.host, args.token)
    console_client = HttpJsonClient(args.console_url, console_token=os.environ.get("BOT_CONSOLE_API_TOKEN", ""))
    print(
        f"[Scheduler] watching host={args.host} target={args.target_image_id} console={args.console_url}",
        flush=True,
    )

    while running:
        sleep_sec = args.poll_sec
        try:
            suggested = run_step(
                game_client, console_client, args.target_image_id, args.prewarm_sec, args.cooldown_sec
            )
            sleep_sec = min(args.poll_sec, suggested)
        except Exception as exc:
            print(f"[Scheduler] error: {exc}", file=sys.stderr, flush=True)
        if args.once:
            break
        time.sleep(max(1.0, sleep_sec))


if __name__ == "__main__":
    main()
