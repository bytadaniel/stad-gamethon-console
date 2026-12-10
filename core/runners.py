from __future__ import annotations

import collections
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from storage import KIND_DOCKER_IMAGES, ConsoleStorage, mask_token


def sanitize_segment(value: str, fallback: str) -> str:
    """Оставляет безопасные символы для имени директории в logs/."""
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_" for c in value.strip())
    return cleaned.strip("._") or fallback


def image_log_dir_rel(img: dict[str, Any]) -> str:
    """Возвращает относительный путь папки логов образа: logs/<world>/<log_name>."""
    world_dir = sanitize_segment(str(img["world_slug"]), "world")
    log_dir = sanitize_segment(str(img.get("log_name") or img["name"]), str(img["id"]))
    return f"logs/{world_dir}/{log_dir}"


def ensure_world_log_dir(root_dir: Path, world_slug: str) -> Path:
    p = root_dir / "logs" / sanitize_segment(world_slug, "world")
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_image_log_dir(root_dir: Path, img: dict[str, Any]) -> Path:
    p = root_dir / image_log_dir_rel(img)
    p.mkdir(parents=True, exist_ok=True)
    return p


def next_round_jsonl_path(root_dir: Path, img: dict[str, Any]) -> str:
    """Выбирает путь для следующего round_n.jsonl внутри logs/<world>/<log_name>/."""
    explicit = str(img.get("record_jsonl", "")).strip()
    if explicit:
        return explicit
    log_dir = ensure_image_log_dir(root_dir, img)
    max_n = 0
    for item in log_dir.iterdir():
        m = re.fullmatch(r"round_(\d+)\.jsonl", item.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return f"{image_log_dir_rel(img)}/round_{max_n + 1}.jsonl"


def effective_record_path(img: dict[str, Any]) -> str:
    """Возвращает настроенный путь JSONL или шаблон logs/<world>/<log_name>/round_n.jsonl."""
    explicit = str(img.get("record_jsonl", "")).strip()
    if explicit:
        return explicit
    return f"{image_log_dir_rel(img)}/round_n.jsonl"


def resolve_entrypoint(img: dict[str, Any]) -> str:
    """Возвращает относительный путь entrypoint для образа (бот, дашборд, планировщик или визуализатор)."""
    custom = str(img.get("entrypoint", "")).strip()
    if custom:
        return custom
    kind = str(img.get("kind", "bot"))
    slug = img["world_slug"]
    if kind == "dashboard":
        return f"console/dashboards/{slug}/dashboard.py"
    if kind == "visualizer":
        return f"console/visualizers/{slug}/visualizer.py"
    if kind == "scheduler":
        return f"console/round_runners/{slug}/scheduler.py"
    return str(img["script_path"]).strip()


def resolve_docker_image(img: dict[str, Any]) -> str:
    kind = str(img.get("kind", "bot"))
    explicit = str(img.get("docker_image", "")).strip()
    if explicit and not (kind != "bot" and explicit == "datsescape-bot:local"):
        return explicit
    return KIND_DOCKER_IMAGES.get(kind, "datsescape-bot:local")


def build_bot_script_args(
    img: dict[str, Any], root_dir: Path, for_docker: bool = False, output_path: str | None = None
) -> list[str]:
    """Собирает CLI-аргументы для запуска скрипта образа из SQLite-записи."""
    script_rel = resolve_entrypoint(img)
    script_path = script_rel if for_docker else str(root_dir / script_rel)
    kind = str(img.get("kind", "bot"))
    token = str(img.get("host_token", "")).strip()
    extra = str(img.get("extra_args", "")).strip()

    if kind in ("dashboard", "visualizer"):
        port = int(img.get("dashboard_port", 8091 if kind == "dashboard" else 8092))
        args = [
            script_path,
            "--host",
            str(img["host_url"]).rstrip("/"),
            "--port",
            str(port),
            "--team-name",
            str(img["team_name"]),
        ]
        if token:
            args.extend(["--token", token])
        if extra:
            args.extend(shlex.split(extra))
        return args

    if kind == "scheduler":
        default_console = (
            os.environ.get("BOT_CONSOLE_INTERNAL_URL", "http://datsescape-console:8090")
            if for_docker
            else f"http://127.0.0.1:{os.environ.get('BOT_CONSOLE_PORT', '8090')}"
        )
        args = [
            script_path,
            "--host",
            str(img["host_url"]).rstrip("/"),
            "--console-url",
            default_console,
            "--target-image-id",
            str(img.get("target_image_id", "")).strip(),
        ]
        if token:
            args.extend(["--token", token])
        if extra:
            args.extend(shlex.split(extra))
        return args

    out_file = output_path or next_round_jsonl_path(root_dir, img)
    args = [
        script_path,
        "--host",
        str(img["host_url"]).rstrip("/"),
        "--output",
        out_file,
        "--max-rps",
        str(img["max_rps"]),
    ]
    if token:
        args.extend(["--token", token])
    if img["world_slug"] == "snake3d" and bool(img.get("collect_suspicious")):
        args.append("--collect-suspicious")
        args.extend(["--suspicious-radius", str(img.get("suspicious_radius", 12))])
    if extra:
        args.extend(shlex.split(extra))
    return args


def is_docker_available(image_name: str = "datsescape-bot:local") -> bool:
    """Проверяет, доступен ли Docker daemon и собран ли образ бота."""
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", image_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


class ImageRuntime:
    """Живое runtime-состояние образа бота поверх конфигурации из SQLite."""

    def __init__(self, image_id: str) -> None:
        self.image_id = image_id
        self.status: str = "stopped"  # stopped | starting | running | restarting | crashed
        self.active_runner: str = ""
        self.pid: int | None = None
        self.container_id: str = ""
        self.started_at: float | None = None
        self.stopped_at: float | None = None
        self.exit_code: int | None = None
        self.restarts: int = 0
        self.last_error: str = ""
        self.pending_restart: bool = False
        self.stop_requested: bool = False
        self.active_token: str = ""
        self.current_log_file: str = ""
        self.runtime_log_path: Path | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=600)
        self.lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None

    def append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        clean = line.rstrip("\r\n")
        if self.active_token:
            clean = clean.replace(self.active_token, mask_token(self.active_token))
        formatted = f"[{ts}] {clean}"
        with self.lock:
            self.logs.append(formatted)
            log_path = self.runtime_log_path
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(formatted + "\n")
            except OSError:
                pass

    def merge_snapshot(self, resolved: dict[str, Any]) -> dict[str, Any]:
        """Объединяет SQLite-запись (без открытого токена) и runtime-метрики."""
        token = str(resolved.pop("host_token", "") or "")
        with self.lock:
            uptime = (
                round(time.time() - self.started_at, 1)
                if (self.status == "running" and self.started_at)
                else 0.0
            )
            return {
                **resolved,
                "collect_suspicious": bool(resolved.get("collect_suspicious")),
                "token_masked": mask_token(token),
                "has_token": bool(token.strip()),
                "log_name": str(resolved.get("log_name") or resolved["name"]),
                "log_dir": image_log_dir_rel(resolved),
                "current_log_file": self.current_log_file or effective_record_path(resolved),
                "effective_record_jsonl": self.current_log_file or effective_record_path(resolved),
                "status": self.status,
                "active_runner": self.active_runner,
                "pid": self.pid,
                "container_id": self.container_id,
                "uptime_sec": uptime,
                "exit_code": self.exit_code,
                "restarts": self.restarts,
                "last_error": self.last_error,
                "pending_restart": self.pending_restart,
            }


class BotManager:
    """Менеджер Worlds -> Teams -> Hosts -> Images -> Runner."""

    def __init__(self, root_dir: Path, db_path: Path | None = None) -> None:
        self.root_dir = root_dir
        self.storage = ConsoleStorage(db_path or (root_dir / "tmp" / "bot_console.db"))
        self._runtimes: dict[str, ImageRuntime] = {}
        self._lock = threading.RLock()
        for w in self.storage.list_worlds():
            ensure_world_log_dir(self.root_dir, w["slug"])
        for img in self.storage.list_images_resolved():
            ensure_image_log_dir(self.root_dir, img)
        self._reconcile_running_containers()

    def _reconcile_running_containers(self) -> None:
        """Подхватывает уже работающие Docker-контейнеры после перезапуска самой консоли."""
        if shutil.which("docker") is None:
            return
        try:
            res = subprocess.run(
                ["docker", "ps", "--filter", "name=datsescape-bot-", "--format", "{{.Names}} {{.ID}}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode != 0:
                return
            for line in res.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                cname, cid = parts[0], parts[1]
                if not cname.startswith("datsescape-bot-"):
                    continue
                image_id = cname[len("datsescape-bot-") :]
                try:
                    img = self.storage.get_image_resolved(image_id)
                except KeyError:
                    continue
                rt = self._get_runtime(image_id)
                log_proc = subprocess.Popen(
                    ["docker", "logs", "--tail", "50", "-f", cname],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                with rt.lock:
                    rt._proc = log_proc
                    rt.active_runner = "docker"
                    rt.container_id = cid[:12]
                    rt.started_at = time.time()
                    rt.status = "running"
                    rt.active_token = str(img.get("host_token", "")).strip()
                t = threading.Thread(
                    target=self._watch_docker, args=(rt, cname, log_proc), daemon=True
                )
                t.start()
        except Exception:
            pass

    def _get_runtime(self, image_id: str) -> ImageRuntime:
        with self._lock:
            rt = self._runtimes.get(image_id)
            if rt is None:
                rt = ImageRuntime(image_id)
                self._runtimes[image_id] = rt
            return rt

    # ---- Worlds ----

    def list_worlds(self) -> list[dict[str, Any]]:
        return self.storage.list_worlds()

    def create_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        w = self.storage.create_world(payload)
        ensure_world_log_dir(self.root_dir, w["slug"])
        return w

    def update_world(self, world_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        w = self.storage.update_world(world_id, payload)
        ensure_world_log_dir(self.root_dir, w["slug"])
        return w

    def delete_world(self, world_id: str) -> None:
        for img in self.storage.list_images_resolved(world_id):
            self.stop_image(img["id"], ignore_missing=True)
        self.storage.delete_world(world_id)

    # ---- Teams ----

    def list_teams(self, world_id: str | None = None) -> list[dict[str, Any]]:
        return self.storage.list_teams(world_id)

    def create_team(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.storage.create_team(payload)

    def update_team(self, team_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.storage.update_team(team_id, payload)

    def delete_team(self, team_id: str) -> None:
        self.storage.delete_team(team_id)

    # ---- Hosts ----

    def list_hosts(self, world_id: str | None = None, team_id: str | None = None) -> list[dict[str, Any]]:
        return self.storage.list_hosts(world_id, team_id)

    def create_host(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.storage.create_host(payload)

    def update_host(self, host_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        updated = self.storage.update_host(host_id, payload)
        for img in self.storage.list_images_resolved(updated["world_id"]):
            if img["host_id"] == host_id:
                rt = self._get_runtime(img["id"])
                with rt.lock:
                    if rt.status in ("running", "starting"):
                        rt.pending_restart = True
        return updated

    def delete_host(self, host_id: str) -> None:
        self.storage.delete_host(host_id)

    # ---- Images + Runner ----

    def list_images(self, world_id: str | None = None, team_id: str | None = None) -> list[dict[str, Any]]:
        rows = self.storage.list_images_resolved(world_id, team_id)
        return [self._get_runtime(r["id"]).merge_snapshot(r) for r in rows]

    def get_image(self, image_id: str) -> dict[str, Any]:
        row = self.storage.get_image_resolved(image_id)
        return self._get_runtime(image_id).merge_snapshot(row)

    def create_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        row = self.storage.create_image(payload)
        ensure_image_log_dir(self.root_dir, row)
        return self._get_runtime(row["id"]).merge_snapshot(row)

    def update_image(self, image_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        row = self.storage.update_image(image_id, payload)
        ensure_image_log_dir(self.root_dir, row)
        rt = self._get_runtime(image_id)
        with rt.lock:
            if rt.status in ("running", "starting"):
                rt.pending_restart = True
        return rt.merge_snapshot(row)

    def delete_image(self, image_id: str) -> None:
        self.stop_image(image_id, ignore_missing=True)
        self.storage.delete_image(image_id)
        with self._lock:
            self._runtimes.pop(image_id, None)

    def get_logs(self, image_id: str, tail: int = 200) -> list[str]:
        self.storage.get_image_resolved(image_id)
        rt = self._get_runtime(image_id)
        with rt.lock:
            items = list(rt.logs)
        return items[-max(1, tail) :]

    def start_image(
        self, image_id: str, round_id: str | None = None, log_file: str | None = None
    ) -> dict[str, Any]:
        if round_id is not None:
            self.storage.update_image(image_id, {"round_id": round_id})
        img = self.storage.get_image_resolved(image_id)
        kind = str(img.get("kind", "bot"))
        for sibling in self.storage.list_images_resolved(img["world_id"]):
            if sibling["id"] == image_id or str(sibling.get("kind", "bot")) != kind:
                continue
            sib_rt = self._get_runtime(sibling["id"])
            with sib_rt.lock:
                if sib_rt.status in ("running", "starting", "restarting"):
                    raise RuntimeError(
                        f"World '{img['world_slug']}' already has running {kind} '{sibling['name']}'. Stop it first."
                    )

        rt = self._get_runtime(image_id)
        with rt.lock:
            if rt.status in ("running", "starting"):
                return rt.merge_snapshot(img)
            rt.stop_requested = False
            rt.pending_restart = False
            rt.last_error = ""
            rt.exit_code = None
            rt.active_token = str(img.get("host_token", "")).strip()
            rt.status = "starting"

        self._spawn_runtime(rt, img, explicit_log_file=log_file)
        return self.get_image(image_id)

    def stop_image(self, image_id: str, ignore_missing: bool = False) -> dict[str, Any] | None:
        try:
            img = self.storage.get_image_resolved(image_id)
        except KeyError:
            if ignore_missing:
                return None
            raise

        rt = self._get_runtime(image_id)
        with rt.lock:
            rt.stop_requested = True
            proc = rt._proc
            runner = rt.active_runner
            container_name = f"datsescape-bot-{image_id}"

        if runner == "docker":
            subprocess.run(
                ["docker", "stop", "-t", "3", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with rt.lock:
            rt._proc = None
            rt.pid = None
            rt.container_id = ""
            rt.status = "stopped"
            rt.pending_restart = False
            rt.stopped_at = time.time()
        rt.append_log("Stopped by console")
        return rt.merge_snapshot(img)

    def restart_image(self, image_id: str) -> dict[str, Any]:
        self.stop_image(image_id)
        rt = self._get_runtime(image_id)
        with rt.lock:
            rt.restarts += 1
        return self.start_image(image_id)

    def get_dashboard_target(self, image_id: str) -> tuple[str, int]:
        img = self.storage.get_image_resolved(image_id)
        kind = str(img.get("kind", "bot"))
        if kind not in ("dashboard", "visualizer"):
            raise ValueError("Image does not expose a web UI")
        rt = self._get_runtime(image_id)
        with rt.lock:
            if rt.status != "running":
                raise RuntimeError("Dashboard container is not running")
            runner = rt.active_runner
        port = int(img.get("dashboard_port", 8091))
        host = f"datsescape-bot-{image_id}" if runner == "docker" else "127.0.0.1"
        return host, port

    def shutdown_all(self, stop_containers: bool | None = None) -> None:
        keep_docker = (
            os.environ.get("BOT_CONSOLE_KEEP_CONTAINERS", "0") == "1"
            if stop_containers is None
            else (not stop_containers)
        )
        for row in self.storage.list_images_resolved():
            rt = self._get_runtime(row["id"])
            with rt.lock:
                runner = rt.active_runner
            if keep_docker and runner == "docker":
                with rt.lock:
                    if rt._proc is not None and rt._proc.poll() is None:
                        rt._proc.terminate()
                continue
            self.stop_image(row["id"], ignore_missing=True)
        self.storage.close()

    def _choose_runner(self, img: dict[str, Any]) -> str:
        mode = str(img.get("runner_mode", "auto"))
        if mode == "docker":
            return "docker"
        if mode == "subprocess":
            return "subprocess"
        return "docker" if is_docker_available(resolve_docker_image(img)) else "subprocess"

    def _spawn_runtime(
        self, rt: ImageRuntime, img: dict[str, Any], explicit_log_file: str | None = None
    ) -> None:
        try:
            kind = str(img.get("kind", "bot"))
            log_dir = ensure_image_log_dir(self.root_dir, img)
            if kind == "bot":
                out_path = explicit_log_file or next_round_jsonl_path(self.root_dir, img)
            else:
                out_path = ""
            with rt.lock:
                rt.current_log_file = out_path
                rt.runtime_log_path = log_dir / "runtime.log"
            if self._choose_runner(img) == "docker":
                self._spawn_docker(rt, img, out_path)
            else:
                self._spawn_subprocess(rt, img, out_path)
        except Exception as exc:
            with rt.lock:
                rt.status = "crashed"
                rt.last_error = str(exc)
            rt.append_log(f"ERROR: {exc}")

    def _spawn_subprocess(self, rt: ImageRuntime, img: dict[str, Any], out_path: str) -> None:
        script_args = build_bot_script_args(img, self.root_dir, for_docker=False, output_path=out_path)
        cmd = [sys.executable, *script_args]
        rec_path = Path(out_path)
        if not rec_path.is_absolute():
            (self.root_dir / rec_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            rec_path.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["BOT_ROUND_ID"] = str(img.get("round_id", ""))
        env["ARENA_HOST"] = str(img["host_url"])

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with rt.lock:
            rt._proc = proc
            rt.active_runner = "subprocess"
            rt.pid = proc.pid
            rt.container_id = ""
            rt.started_at = time.time()
            rt.status = "running"

        rt.append_log(
            f"Started subprocess PID={proc.pid} world={img['world_slug']} team={img['team_name']} host={img['host_url']}"
        )
        t = threading.Thread(target=self._watch_process, args=(rt, proc), daemon=True)
        t.start()

    def _spawn_docker(self, rt: ImageRuntime, img: dict[str, Any], out_path: str) -> None:
        container_name = f"datsescape-bot-{img['id']}"
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        script_args = build_bot_script_args(img, self.root_dir, for_docker=True, output_path=out_path)
        (self.root_dir / "logs").mkdir(parents=True, exist_ok=True)
        volumes_from = os.environ.get("BOT_CONSOLE_VOLUMES_FROM", "").strip()
        volume_args = (
            ["--volumes-from", volumes_from]
            if volumes_from
            else [
                "-v",
                f"{(self.root_dir / 'logs').resolve()}:/app/logs",
            ]
        )

        docker_net = os.environ.get("BOT_CONSOLE_DOCKER_NETWORK", "").strip()
        net_args = ["--network", docker_net] if docker_net else []

        docker_cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--add-host=host.docker.internal:host-gateway",
            *net_args,
            *volume_args,
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            f"BOT_ROUND_ID={img.get('round_id', '')}",
            resolve_docker_image(img),
            "python3",
            *script_args,
        ]
        res = subprocess.run(docker_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            err = res.stderr.strip() or f"docker run failed ({res.returncode})"
            with rt.lock:
                rt.status = "crashed"
                rt.last_error = err
            rt.append_log(f"ERROR: {err}")
            return

        cid = res.stdout.strip()[:12]
        log_proc = subprocess.Popen(
            ["docker", "logs", "-f", container_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with rt.lock:
            rt._proc = log_proc
            rt.active_runner = "docker"
            rt.pid = None
            rt.container_id = cid
            rt.started_at = time.time()
            rt.status = "running"

        rt.append_log(
            f"Started container {container_name} ({cid}) world={img['world_slug']} team={img['team_name']} host={img['host_url']}"
        )
        t = threading.Thread(
            target=self._watch_docker, args=(rt, container_name, log_proc), daemon=True
        )
        t.start()

    def _watch_process(self, rt: ImageRuntime, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    rt.append_log(line)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
        code = proc.wait()
        self._handle_exit(rt, code)

    def _watch_docker(
        self, rt: ImageRuntime, container_name: str, log_proc: subprocess.Popen[str]
    ) -> None:
        try:
            if log_proc.stdout is not None:
                for line in log_proc.stdout:
                    rt.append_log(line)
        finally:
            if log_proc.stdout is not None:
                log_proc.stdout.close()
        log_proc.wait()
        insp = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.ExitCode}}", container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            code = int(insp.stdout.strip())
        except Exception:
            code = 1
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        self._handle_exit(rt, code)

    def _handle_exit(self, rt: ImageRuntime, exit_code: int) -> None:
        with rt.lock:
            rt._proc = None
            rt.pid = None
            rt.container_id = ""
            rt.exit_code = exit_code
            rt.stopped_at = time.time()
            if rt.stop_requested:
                rt.status = "stopped"
                return

        try:
            img = self.storage.get_image_resolved(rt.image_id)
        except KeyError:
            with rt.lock:
                rt.status = "stopped"
            return

        policy = str(img.get("restart_policy", "on-failure"))
        should_restart = policy == "always" or (policy == "on-failure" and exit_code != 0)
        with rt.lock:
            if not should_restart:
                rt.status = "stopped" if exit_code == 0 else "crashed"
                if exit_code != 0:
                    rt.last_error = f"exit code {exit_code}"
                rt.append_log(f"Process exited with code {exit_code}")
                return
            rt.status = "restarting"
            rt.restarts += 1
            rt.last_error = f"restarting after exit code {exit_code}"

        rt.append_log(f"Process exited ({exit_code}), auto-restarting in 1.5s...")
        time.sleep(1.5)
        with rt.lock:
            if rt.stop_requested:
                rt.status = "stopped"
                return
            rt.active_token = str(img.get("host_token", "")).strip()
            rt.pending_restart = False
        self._spawn_runtime(rt, img)
