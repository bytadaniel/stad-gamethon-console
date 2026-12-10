from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


KIND_DOCKER_IMAGES: dict[str, str] = {
    "bot": "datsescape-bot:local",
    "dashboard": "datsescape-dashboard:local",
    "scheduler": "datsescape-round-runner:local",
    "visualizer": "datsescape-visualizer:local",
}


def mask_token(token: str) -> str:
    """Маскирует секретный токен для безопасного отображения в API и UI."""
    t = token.strip()
    if not t:
        return ""
    if len(t) <= 8:
        return "***"
    return f"{t[:4]}...{t[-4:]}"


class ConsoleStorage:
    """SQLite-хранилище: World -> Team -> Host (с токеном) -> Image."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema()
            self._seed_defaults()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS worlds (
                id TEXT PRIMARY KEY,
                slug TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                script_path TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS teams (
                id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL REFERENCES worlds(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hosts (
                id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL REFERENCES worlds(id) ON DELETE CASCADE,
                team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                host_url TEXT NOT NULL,
                token TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL REFERENCES worlds(id) ON DELETE CASCADE,
                team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE RESTRICT,
                host_id TEXT NOT NULL REFERENCES hosts(id) ON DELETE RESTRICT,
                name TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'bot',
                entrypoint TEXT NOT NULL DEFAULT '',
                dashboard_port INTEGER NOT NULL DEFAULT 8091,
                target_image_id TEXT NOT NULL DEFAULT '',
                log_name TEXT NOT NULL DEFAULT '',
                round_id TEXT NOT NULL DEFAULT '',
                max_rps REAL NOT NULL DEFAULT 2.5,
                collect_suspicious INTEGER NOT NULL DEFAULT 0,
                suspicious_radius INTEGER NOT NULL DEFAULT 12,
                extra_args TEXT NOT NULL DEFAULT '',
                record_jsonl TEXT NOT NULL DEFAULT '',
                restart_policy TEXT NOT NULL DEFAULT 'on-failure',
                runner_mode TEXT NOT NULL DEFAULT 'auto',
                docker_image TEXT NOT NULL DEFAULT 'datsescape-bot:local',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(images)").fetchall()}
        if "log_name" not in cols:
            self._conn.execute("ALTER TABLE images ADD COLUMN log_name TEXT NOT NULL DEFAULT ''")
        if "kind" not in cols:
            self._conn.execute("ALTER TABLE images ADD COLUMN kind TEXT NOT NULL DEFAULT 'bot'")
        if "entrypoint" not in cols:
            self._conn.execute("ALTER TABLE images ADD COLUMN entrypoint TEXT NOT NULL DEFAULT ''")
        if "dashboard_port" not in cols:
            self._conn.execute("ALTER TABLE images ADD COLUMN dashboard_port INTEGER NOT NULL DEFAULT 8091")
        if "target_image_id" not in cols:
            self._conn.execute("ALTER TABLE images ADD COLUMN target_image_id TEXT NOT NULL DEFAULT ''")
        self._conn.execute(
            "UPDATE worlds SET script_path = 'console/' || script_path WHERE script_path LIKE 'bots/%'"
        )
        for k, img_name in KIND_DOCKER_IMAGES.items():
            self._conn.execute(
                "UPDATE images SET docker_image = ? WHERE kind = ? AND docker_image IN ('datsescape-bot:local', 'datsescape-scheduler:local')",
                (img_name, k),
            )
        self._conn.commit()

    def _seed_defaults(self) -> None:
        count = self._conn.execute("SELECT COUNT(*) FROM worlds").fetchone()[0]
        if count > 0:
            return
        now = time.time()
        for wid, slug, name, script_path in (
            ("snake3d", "snake3d", "Snake3D (DatsNewWay)", "console/bots/snake3d/bot.py"),
            ("datsescape", "datsescape", "DatsEscape", "console/bots/datsescape/bot.py"),
        ):
            self._conn.execute(
                "INSERT INTO worlds(id, slug, name, script_path, created_at) VALUES (?, ?, ?, ?, ?)",
                (wid, slug, name, script_path, now),
            )
        self._conn.commit()

    # ---- Worlds ----

    def list_worlds(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM worlds ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_world(self, world_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM worlds WHERE id = ?", (world_id,)).fetchone()
            if row is None:
                raise KeyError(f"Мир {world_id} не найден")
            return dict(row)

    def create_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        slug = str(payload.get("slug", "")).strip()
        name = str(payload.get("name") or slug).strip()
        script_path = str(payload.get("script_path") or f"console/bots/{slug}/bot.py").strip()
        if not slug:
            raise ValueError("Требуется slug мира")
        wid = str(payload.get("id") or slug).strip()
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO worlds(id, slug, name, script_path, created_at) VALUES (?, ?, ?, ?, ?)",
                (wid, slug, name, script_path, now),
            )
            self._conn.commit()
            return self.get_world(wid)

    def update_world(self, world_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_world(world_id)
        slug = str(payload.get("slug", cur["slug"])).strip()
        name = str(payload.get("name", cur["name"])).strip()
        script_path = str(payload.get("script_path", cur["script_path"])).strip()
        if not slug or not name or not script_path:
            raise ValueError("slug, name и script_path не могут быть пустыми")
        with self._lock:
            self._conn.execute(
                "UPDATE worlds SET slug = ?, name = ?, script_path = ? WHERE id = ?",
                (slug, name, script_path, world_id),
            )
            self._conn.commit()
            return self.get_world(world_id)

    def delete_world(self, world_id: str) -> None:
        with self._lock:
            cur = self._conn.execute("DELETE FROM worlds WHERE id = ?", (world_id,))
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Мир {world_id} не найден")

    # ---- Teams ----

    def list_teams(self, world_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if world_id:
                rows = self._conn.execute(
                    "SELECT * FROM teams WHERE world_id = ? ORDER BY created_at ASC", (world_id,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM teams ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_team(self, team_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM teams WHERE id = ?", (team_id,)).fetchone()
            if row is None:
                raise KeyError(f"Команда {team_id} не найдена")
            return dict(row)

    def create_team(self, payload: dict[str, Any]) -> dict[str, Any]:
        world_id = str(payload.get("world_id", "")).strip()
        name = str(payload.get("name", "")).strip()
        notes = str(payload.get("notes", "")).strip()
        if not world_id or not name:
            raise ValueError("Требуются world_id и name команды")
        self.get_world(world_id)
        tid = str(payload.get("id") or uuid.uuid4().hex[:8]).strip()
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO teams(id, world_id, name, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                (tid, world_id, name, notes, now),
            )
            self._conn.commit()
            return self.get_team(tid)

    def update_team(self, team_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_team(team_id)
        name = str(payload.get("name", cur["name"])).strip()
        notes = str(payload.get("notes", cur["notes"])).strip()
        if not name:
            raise ValueError("Имя команды не может быть пустым")
        with self._lock:
            self._conn.execute(
                "UPDATE teams SET name = ?, notes = ? WHERE id = ?",
                (name, notes, team_id),
            )
            self._conn.commit()
            return self.get_team(team_id)

    def delete_team(self, team_id: str) -> None:
        with self._lock:
            try:
                cur = self._conn.execute("DELETE FROM teams WHERE id = ?", (team_id,))
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise RuntimeError("Нельзя удалить команду, пока к ней привязаны образы") from exc
            if cur.rowcount == 0:
                raise KeyError(f"Команда {team_id} не найдена")

    # ---- Hosts (привязаны к Team, содержат URL и токен) ----

    def list_hosts(self, world_id: str | None = None, team_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT h.*, t.name AS team_name
            FROM hosts h
            JOIN teams t ON t.id = h.team_id
            WHERE 1=1
        """
        params: list[Any] = []
        if world_id:
            query += " AND h.world_id = ?"
            params.append(world_id)
        if team_id:
            query += " AND h.team_id = ?"
            params.append(team_id)
        query += " ORDER BY h.created_at ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [self._public_host(dict(r)) for r in rows]

    def get_host_raw(self, host_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT h.*, t.name AS team_name
                FROM hosts h
                JOIN teams t ON t.id = h.team_id
                WHERE h.id = ?
                """,
                (host_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Хост {host_id} не найден")
            return dict(row)

    def create_host(self, payload: dict[str, Any]) -> dict[str, Any]:
        world_id = str(payload.get("world_id", "")).strip()
        team_id = str(payload.get("team_id", "")).strip()
        name = str(payload.get("name", "")).strip()
        host_url = str(payload.get("host_url", "")).strip().rstrip("/")
        token = str(payload.get("token", "")).strip()
        if not world_id or not team_id or not name or not host_url:
            raise ValueError("Требуются world_id, team_id, name и host_url")
        team = self.get_team(team_id)
        if team["world_id"] != world_id:
            raise ValueError("Команда принадлежит другому миру")
        hid = str(payload.get("id") or uuid.uuid4().hex[:8]).strip()
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO hosts(id, world_id, team_id, name, host_url, token, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (hid, world_id, team_id, name, host_url, token, now),
            )
            self._conn.commit()
            return self._public_host(self.get_host_raw(hid))

    def update_host(self, host_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_host_raw(host_id)
        name = str(payload.get("name", cur["name"])).strip()
        host_url = str(payload.get("host_url", cur["host_url"])).strip().rstrip("/")
        token_in = payload.get("token")
        token = str(token_in).strip() if (token_in is not None and str(token_in).strip()) else cur["token"]
        if not name or not host_url:
            raise ValueError("name и host_url не могут быть пустыми")
        with self._lock:
            self._conn.execute(
                "UPDATE hosts SET name = ?, host_url = ?, token = ? WHERE id = ?",
                (name, host_url, token, host_id),
            )
            self._conn.commit()
            return self._public_host(self.get_host_raw(host_id))

    def delete_host(self, host_id: str) -> None:
        with self._lock:
            try:
                cur = self._conn.execute("DELETE FROM hosts WHERE id = ?", (host_id,))
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise RuntimeError("Нельзя удалить хост, пока к нему привязаны образы") from exc
            if cur.rowcount == 0:
                raise KeyError(f"Хост {host_id} не найден")

    @staticmethod
    def _public_host(row: dict[str, Any]) -> dict[str, Any]:
        tok = str(row.pop("token", "") or "")
        row["token_masked"] = mask_token(tok)
        row["has_token"] = bool(tok.strip())
        return row

    # ---- Images (привязаны к World + Team + Host) ----

    def list_images_resolved(
        self, world_id: str | None = None, team_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT
                i.*,
                w.slug AS world_slug,
                w.name AS world_name,
                w.script_path AS script_path,
                t.name AS team_name,
                h.name AS host_name,
                h.host_url AS host_url,
                h.token AS host_token
            FROM images i
            JOIN worlds w ON w.id = i.world_id
            JOIN teams t ON t.id = i.team_id
            JOIN hosts h ON h.id = i.host_id
            WHERE 1=1
        """
        params: list[Any] = []
        if world_id:
            query += " AND i.world_id = ?"
            params.append(world_id)
        if team_id:
            query += " AND i.team_id = ?"
            params.append(team_id)
        query += " ORDER BY i.created_at ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_image_resolved(self, image_id: str) -> dict[str, Any]:
        query = """
            SELECT
                i.*,
                w.slug AS world_slug,
                w.name AS world_name,
                w.script_path AS script_path,
                t.name AS team_name,
                h.name AS host_name,
                h.host_url AS host_url,
                h.token AS host_token
            FROM images i
            JOIN worlds w ON w.id = i.world_id
            JOIN teams t ON t.id = i.team_id
            JOIN hosts h ON h.id = i.host_id
            WHERE i.id = ?
        """
        with self._lock:
            row = self._conn.execute(query, (image_id,)).fetchone()
            if row is None:
                raise KeyError(f"Образ {image_id} не найден")
            return dict(row)

    def create_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        world_id = str(payload.get("world_id", "")).strip()
        team_id = str(payload.get("team_id", "")).strip()
        host_id = str(payload.get("host_id", "")).strip()
        if not world_id or not team_id or not host_id:
            raise ValueError("Требуются world_id, team_id и host_id")

        self.get_world(world_id)
        team = self.get_team(team_id)
        host = self.get_host_raw(host_id)
        if team["world_id"] != world_id or host["world_id"] != world_id or host["team_id"] != team_id:
            raise ValueError("Хост и команда должны принадлежать выбранному миру, а хост — команде")

        iid = str(payload.get("id") or uuid.uuid4().hex[:8]).strip()
        name = str(payload.get("name") or f"{world_id}-{team['name']}-{host['name']}").strip()
        kind = str(payload.get("kind", "bot")).strip()
        if kind not in ("bot", "dashboard", "scheduler", "visualizer"):
            raise ValueError(f"Invalid image kind: {kind}")
        entrypoint = str(payload.get("entrypoint", "")).strip()
        dashboard_port = int(payload.get("dashboard_port", 8091))
        target_image_id = str(payload.get("target_image_id", "")).strip()
        log_name = str(payload.get("log_name") or name).strip()
        restart_policy = str(payload.get("restart_policy", "on-failure")).strip()
        if restart_policy not in ("no", "on-failure", "always"):
            raise ValueError(f"Некорректный restart_policy: {restart_policy}")
        runner_mode = str(payload.get("runner_mode", "auto")).strip()
        if runner_mode not in ("auto", "subprocess", "docker"):
            raise ValueError(f"Некорректный runner_mode: {runner_mode}")

        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO images(
                    id, world_id, team_id, host_id, name, kind, entrypoint, dashboard_port, target_image_id, log_name, round_id,
                    max_rps, collect_suspicious, suspicious_radius, extra_args,
                    record_jsonl, restart_policy, runner_mode, docker_image,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iid,
                    world_id,
                    team_id,
                    host_id,
                    name,
                    kind,
                    entrypoint,
                    dashboard_port,
                    target_image_id,
                    log_name,
                    str(payload.get("round_id", "")).strip(),
                    float(payload.get("max_rps", 2.5)),
                    1 if bool(payload.get("collect_suspicious", False)) else 0,
                    int(payload.get("suspicious_radius", 12)),
                    str(payload.get("extra_args", "")).strip(),
                    str(payload.get("record_jsonl", "")).strip(),
                    restart_policy,
                    runner_mode,
                    str(payload.get("docker_image") or KIND_DOCKER_IMAGES[kind]).strip(),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_image_resolved(iid)

    def update_image(self, image_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_image_resolved(image_id)
        world_id = cur["world_id"]
        team_id = str(payload.get("team_id", cur["team_id"])).strip()
        host_id = str(payload.get("host_id", cur["host_id"])).strip()
        team = self.get_team(team_id)
        host = self.get_host_raw(host_id)
        if team["world_id"] != world_id or host["world_id"] != world_id or host["team_id"] != team_id:
            raise ValueError("Хост должен принадлежать выбранной команде и миру")

        restart_policy = str(payload.get("restart_policy", cur["restart_policy"])).strip()
        if restart_policy not in ("no", "on-failure", "always"):
            raise ValueError(f"Некорректный restart_policy: {restart_policy}")
        runner_mode = str(payload.get("runner_mode", cur["runner_mode"])).strip()
        if runner_mode not in ("auto", "subprocess", "docker"):
            raise ValueError(f"Некорректный runner_mode: {runner_mode}")

        collect_val = (
            bool(payload["collect_suspicious"])
            if "collect_suspicious" in payload
            else bool(cur["collect_suspicious"])
        )
        new_name = str(payload.get("name", cur["name"])).strip()
        new_log_name = str(payload.get("log_name", cur.get("log_name") or new_name)).strip() or new_name
        kind = str(payload.get("kind", cur.get("kind", "bot"))).strip()
        if kind not in ("bot", "dashboard", "scheduler", "visualizer"):
            raise ValueError(f"Invalid image kind: {kind}")
        entrypoint = str(payload.get("entrypoint", cur.get("entrypoint", ""))).strip()
        dashboard_port = int(payload.get("dashboard_port", cur.get("dashboard_port", 8091)))
        target_image_id = str(payload.get("target_image_id", cur.get("target_image_id", ""))).strip()
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE images SET
                    team_id = ?, host_id = ?, name = ?, kind = ?, entrypoint = ?, dashboard_port = ?, target_image_id = ?,
                    log_name = ?, round_id = ?,
                    max_rps = ?, collect_suspicious = ?, suspicious_radius = ?,
                    extra_args = ?, record_jsonl = ?, restart_policy = ?,
                    runner_mode = ?, docker_image = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    team_id,
                    host_id,
                    new_name,
                    kind,
                    entrypoint,
                    dashboard_port,
                    target_image_id,
                    new_log_name,
                    str(payload.get("round_id", cur["round_id"])).strip(),
                    float(payload.get("max_rps", cur["max_rps"])),
                    1 if collect_val else 0,
                    int(payload.get("suspicious_radius", cur["suspicious_radius"])),
                    str(payload.get("extra_args", cur["extra_args"])).strip(),
                    str(payload.get("record_jsonl", cur["record_jsonl"])).strip(),
                    restart_policy,
                    runner_mode,
                    str(payload.get("docker_image") or KIND_DOCKER_IMAGES[kind]).strip(),
                    now,
                    image_id,
                ),
            )
            self._conn.commit()
            return self.get_image_resolved(image_id)

    def delete_image(self, image_id: str) -> None:
        with self._lock:
            cur = self._conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Образ {image_id} не найден")
