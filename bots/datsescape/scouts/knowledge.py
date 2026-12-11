"""Память стратегии «зонды и носильщики» поверх общей MapMemory.

MapMemory (planner.py) хранит клетки/стены/лут в пределах раунда; её мы не меняем.
Здесь то, чего ей не хватает (см. docs/scouts_shared_changes.md):
- безопасный слой: клетки, по которым наша мышь прошла без ловушки, + зона у спавна;
- люки и телепорты по moves[].reason с позицией из moves[].position;
- рельсы и прогноз шаров (6 клеток за ход, отскок от стены), «призраки» вне обзора;
- походы: начало, потери, эвакуации, застревание фронта;
- сохранение между раундами (карта и люки по логам одинаковы во всех раундах).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import ScoutsConfig
from .paths import STEPS, Vec2, manhattan

DIRS: dict[str, Vec2] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
DEFAULT_SIZE = 911
MAX_HP = 100


def pt(raw: Any) -> Vec2 | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return None
    return None


def mouse_coins(m: dict[str, Any]) -> int:
    p = m.get("pocket") or {}
    return int(p.get("coins", 0) or 0) if isinstance(p, dict) else 0


def mouse_cheese(m: dict[str, Any]) -> int:
    p = m.get("pocket") or {}
    return int(p.get("cheese", 0) or 0) if isinstance(p, dict) else 0


def mouse_eq(m: dict[str, Any], key: str) -> int:
    eq = m.get("equipment") or {}
    return int(eq.get(key, 0) or 0) if isinstance(eq, dict) else 0


def pocket_caps(m: dict[str, Any]) -> tuple[int, int]:
    bonus = 2 if mouse_eq(m, "belt") > 0 else 0
    return 5 + bonus, 2 + bonus


class Ball:
    __slots__ = ("pos", "facing", "active", "turn")

    def __init__(self, pos: Vec2, facing: Vec2, active: bool, turn: int) -> None:
        self.pos = pos
        self.facing = facing
        self.active = active
        self.turn = turn


class Knowledge:
    def __init__(self, cfg: ScoutsConfig, persist_path: Path | None = None) -> None:
        self.cfg = cfg
        self.persist_path = persist_path
        # --- постоянное (переживает раунд) ---
        self.size = DEFAULT_SIZE
        self.walls: set[Vec2] = set()
        self.floor: set[Vec2] = set()
        self.safe: set[Vec2] = set()          # пройдено нашей мышью без ловушки
        self.hatches: set[Vec2] = set()
        self.teleports: set[Vec2] = set()
        self.rails: set[Vec2] = set()
        self.spawn_blocks: set[Vec2] = set()  # вход в чужой спавн (reason=spawn)
        self.spawns: list[Vec2] = []
        # --- в пределах раунда ---
        self.round_id = ""
        self.turn = 0
        self.conflicts = 0
        self.balls: list[Ball] = []           # видимые сейчас + призраки
        self._prev_sweeps: list[set[Vec2]] = []
        self.prev_mice: dict[str, dict[str, Any]] = {}
        self.sent_paths: dict[str, list[Vec2]] = {}
        self.trails: dict[str, list[Vec2]] = {}
        # --- поход ---
        self.expedition = 0
        self.exp_start_turn = 0
        self.exp_spawn: Vec2 | None = None
        self.exp_losses = 0
        self.exp_evacuated = 0
        self.exp_best_d = 10**9
        self.exp_best_turn = 0
        self.exp_explore_turn = 0  # последний ход, когда разведка открыла новые клетки
        self.total_losses = 0
        self.total_evacuated = 0
        self.events: list[dict[str, Any]] = []  # события хода для лога (scouts_events)
        # --- исследование лабиринта (выводится из карты, не сохраняется) ---
        self.frontier: set[Vec2] = set()      # известный пол рядом с неизвестной клеткой
        self.dead: set[Vec2] = set()          # тупики: залиты, выхода через них нет
        self.visits: dict[Vec2, int] = {}     # сколько раз наши мыши стояли на клетке (за раунд)
        self.bad_targets: dict[Vec2, int] = {}  # цели разведки, к которым не смогли подойти -> ход
        self._dead_turn = -10**9
        self._terrain_changed = True
        self._dirty = False
        self._last_save_turn = -1
        self.load()

    # ------------------------------------------------------------------ geometry
    @property
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, v: int) -> None:
        self._size = v
        c = v // 2
        self.center: Vec2 = (c, c)
        self._disc_r2 = max(0, c - 3) ** 2

    def in_disc(self, c: Vec2) -> bool:
        dx = c[0] - self.center[0]
        dy = c[1] - self.center[1]
        return dx * dx + dy * dy <= self._disc_r2

    def is_exit_pad(self, c: Vec2) -> bool:
        cx, cy = self.center
        return abs(c[0] - cx) <= self.cfg.exit_radius and abs(c[1] - cy) <= self.cfg.exit_radius

    def is_blocked(self, c: Vec2) -> bool:
        return c in self.walls or c in self.spawn_blocks

    @property
    def spawn_halo(self) -> set[Vec2]:
        """Клетки в пределах 2 (Чебышёв) от известных входов в чужой спавн (reason=spawn).
        Сервер отбивает весь край чужой зоны, а мы узнаём её по одной клетке за отскок:
        без ореола путь упирается в соседнюю клетку того же края (живой test-18)."""
        n = len(self.spawn_blocks)
        if getattr(self, "_halo_n", -1) != n:
            halo: set[Vec2] = set()
            for bx, by in self.spawn_blocks:
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        halo.add((bx + dx, by + dy))
            self._halo, self._halo_n = halo, n
        return self._halo

    def is_trap(self, c: Vec2) -> bool:
        return c in self.hatches or c in self.teleports

    def near_spawn(self, c: Vec2) -> bool:
        r = self.cfg.spawn_safe_radius
        return any(manhattan(c, s) <= r for s in self.spawns)

    def is_safe(self, c: Vec2) -> bool:
        """Безопасный слой: проходимо и без известных/возможных скрытых ловушек."""
        if self.is_blocked(c) or self.is_trap(c):
            return False
        if c in self.safe:
            return True
        if c in self.floor and (self.near_spawn(c) or self.is_exit_pad(c)):
            return True
        return False

    def dist_to_center(self, c: Vec2) -> int:
        return manhattan(c, self.center)

    # ------------------------------------------------------------------ update
    def update(self, state: dict[str, Any]) -> None:
        self.events = []
        rid = str(state.get("roundId", ""))
        self.turn = int(state.get("turnNo") or 0)
        if rid and rid != self.round_id:
            self._new_round(rid)
        size = pt(state.get("size"))
        if size is not None and size[0] > 10:
            self.size = size[0]

        before = (len(self.walls), len(self.floor), len(self.hatches), len(self.teleports), len(self.spawn_blocks))
        new_cells = self._merge_terrain(state)
        mice = {str(m.get("id")): m for m in (state.get("mice") or ()) if m.get("id") and pt(m.get("position"))}
        self._process_moves(state, mice)
        self._track_expedition(mice)
        for mid, m in mice.items():
            p = pt(m.get("position"))
            if p is not None and not self.is_trap(p):
                self._mark_safe([p])
            if p is not None:
                self.visits[p] = self.visits.get(p, 0) + 1
            tr = self.trails.setdefault(mid, [])
            tr.append(p)
            del tr[:-16]
        after = (len(self.walls), len(self.floor), len(self.hatches), len(self.teleports), len(self.spawn_blocks))
        if after[1] - before[1] >= 3:
            self.exp_explore_turn = self.turn
        if after != before:
            self._terrain_changed = True
            self._refresh_frontier(new_cells | self._move_cells)
        here = {p for p in (pt(m.get("position")) for m in mice.values()) if p is not None}
        self.refresh_dead(sources=here, force=bool(here & self.dead))
        self._update_balls(state)
        self.prev_mice = {
            mid: {"pos": pt(m.get("position")), "hp": int(m.get("hp") or 0), "coins": mouse_coins(m)}
            for mid, m in mice.items()
        }
        self.maybe_save()

    def _new_round(self, rid: str) -> None:
        if self.round_id:
            self.save(force=True)
        self.round_id = rid
        self.conflicts = 0
        self.balls = []
        self.prev_mice = {}
        self.sent_paths = {}
        self.trails = {}
        self.expedition = 0
        self.exp_spawn = None
        self.exp_losses = 0
        self.exp_evacuated = 0
        self.total_losses = 0
        self.total_evacuated = 0
        self.visits = {}
        self.bad_targets = {}

    def _merge_terrain(self, state: dict[str, Any]) -> None:
        new_walls = {p for p in map(pt, state.get("walls") or ()) if p is not None}
        new_floor = {p for p in map(pt, state.get("cells") or ()) if p is not None}
        # Сверяем с сохранённой картой: если карта в новом раунде другая — забываем её.
        clash = len(new_walls & self.floor) + len(new_floor & self.walls)
        if clash:
            self.conflicts += clash
            if self.conflicts > 30:
                self._forget_map()
            else:
                self.floor -= new_walls
                self.walls -= new_floor
                self.safe -= new_walls
        self.walls |= new_walls
        self.floor |= new_floor
        return new_walls | new_floor

    def _forget_map(self) -> None:
        self.walls.clear()
        self.floor.clear()
        self.safe.clear()
        self.hatches.clear()
        self.teleports.clear()
        self.rails.clear()
        self.spawn_blocks.clear()
        self.spawns.clear()
        self.conflicts = 0
        self.frontier.clear()
        self.dead.clear()
        self.bad_targets.clear()
        self.events.append({"type": "map_reset"})

    def _mark_safe(self, cells: list[Vec2]) -> None:
        for c in cells:
            if c not in self.safe and not self.is_trap(c) and not self.is_blocked(c):
                self.safe.add(c)
                self._dirty = True

    def _process_moves(self, state: dict[str, Any], mice: dict[str, dict[str, Any]]) -> None:
        ball_hit_ids = {
            str(ev.get("mouseId"))
            for ev in (state.get("trapEvents") or ())
            if isinstance(ev, dict) and str(ev.get("type", "ball")) == "ball"
        }
        self._move_cells: set[Vec2] = set()
        for mv in state.get("moves") or ():
            if not isinstance(mv, dict):
                continue
            mid = str(mv.get("mouseId", ""))
            path = self.sent_paths.get(mid) or []
            if str(mv.get("action", "move")) != "move" or not path:
                continue
            steps = max(0, min(int(mv.get("steps") or 0), len(path)))
            reason = mv.get("reason")
            mpos = pt(mv.get("position"))
            if not reason:
                self._mark_safe(path[:steps])
            elif reason in ("wall", "spawn"):
                self._mark_safe(path[:steps])
                if steps < len(path):
                    blk = path[steps]
                    self._move_cells.add(blk)
                    if reason == "wall":
                        self.walls.add(blk)
                        self.floor.discard(blk)
                        self.safe.discard(blk)
                    else:
                        self.spawn_blocks.add(blk)
                    self._dirty = True
            elif reason == "collision":
                self._mark_safe(path[:steps])
            elif reason == "trap":
                prev = self.prev_mice.get(mid) or {}
                prev_hp = int(prev.get("hp") or MAX_HP)
                cur = mice.get(mid)
                drop = prev_hp - int(cur.get("hp") or 0) if cur else prev_hp
                is_ball = mid in ball_hit_ids or (cur is not None and drop >= 65) or (
                    cur is None and self._ball_could_hit(path[: steps + 1])
                )
                if is_ball:
                    self._mark_safe(path[:steps])
                    self.events.append({"type": "ball_hit", "mouse": mid, "pos": list(mpos or path[0])})
                    continue
                hatch = mpos if mpos is not None else path[max(0, steps - 1)]
                self.hatches.add(hatch)
                self._move_cells.add(hatch)
                self.safe.discard(hatch)
                self._dirty = True
                idx = path.index(hatch) if hatch in path else steps
                self._mark_safe(path[:idx])
                self.events.append({"type": "hatch", "mouse": mid, "pos": list(hatch)})
            elif reason == "teleport":
                # Клетка телепорта — последняя пройденная клетка пути (steps её учитывает).
                tp = path[steps - 1] if steps >= 1 else path[0]
                self.teleports.add(tp)
                self._move_cells.add(tp)
                self.safe.discard(tp)
                self._dirty = True
                self._mark_safe(path[: max(0, steps - 1)])
                self.events.append({"type": "teleport", "mouse": mid, "pos": list(tp)})

    def _ball_could_hit(self, cells: list[Vec2]) -> bool:
        cs = set(cells)
        return any(cs & sweep for sweep in self._prev_sweeps)

    def _track_expedition(self, mice: dict[str, dict[str, Any]]) -> None:
        # Пропавшие с прошлого хода мыши: эвакуация (были у выхода/шли в него) или потеря.
        for mid, prev in self.prev_mice.items():
            if mid in mice:
                continue
            last_path = self.sent_paths.get(mid) or []
            went_exit = any(self.is_exit_pad(c) for c in last_path[-1:]) or (
                prev.get("pos") is not None and self.is_exit_pad(prev["pos"])
            )
            if went_exit:
                self.exp_evacuated += 1
                self.total_evacuated += 1
                self._mark_safe(last_path)
                self.events.append({"type": "evacuated", "mouse": mid, "coins": prev.get("coins", 0)})
            else:
                self.exp_losses += 1
                self.total_losses += 1
                self.events.append(
                    {"type": "lost", "mouse": mid, "coins": prev.get("coins", 0), "pos": list(prev.get("pos") or ())}
                )
        if mice and not self.prev_mice:
            self.expedition += 1
            self.exp_start_turn = self.turn
            self.exp_losses = 0
            self.exp_evacuated = 0
            pts = [pt(m.get("position")) for m in mice.values()]
            sx = sum(p[0] for p in pts) // len(pts)
            sy = sum(p[1] for p in pts) // len(pts)
            fresh = all(manhattan(p, (sx, sy)) <= 6 for p in pts) and all(
                int(m.get("hp") or 0) >= MAX_HP for m in mice.values()
            )
            if fresh:
                self.exp_spawn = (sx, sy)
                if all(manhattan(self.exp_spawn, s) > 5 for s in self.spawns):
                    self.spawns.append(self.exp_spawn)
                    self._dirty = True
            else:
                # Бот перезапущен посреди похода: фаза спавна уже прошла.
                self.exp_spawn = None
                self.exp_start_turn = self.turn - 10 * self.cfg.spawn_loot_turns
            self.exp_best_d = 10**9
            self.exp_best_turn = self.turn
            self.exp_explore_turn = self.turn
            self.events.append({"type": "expedition", "n": self.expedition, "spawn": list(self.exp_spawn or ())})
        for m in mice.values():
            d = self.dist_to_center(pt(m.get("position")))
            if d < self.exp_best_d:
                self.exp_best_d = d
                self.exp_best_turn = self.turn

    # ------------------------------------------------------------------ maze exploration
    def is_known(self, c: Vec2) -> bool:
        return c in self.floor or c in self.walls

    def is_open(self, c: Vec2) -> bool:
        """Известный пол, по которому можно ходить зонду (ловушки и чужие спавны — как стены)."""
        return c in self.floor and not self.is_blocked(c) and not self.is_trap(c)

    def unknown_neighbors(self, c: Vec2) -> int:
        return sum(
            1
            for n in ((c[0] + dx, c[1] + dy) for dx, dy in STEPS)
            if not self.is_known(n) and self.in_disc(n)
        )

    def _check_frontier(self, c: Vec2) -> None:
        if self.is_open(c) and self.unknown_neighbors(c) > 0:
            self.frontier.add(c)
        else:
            self.frontier.discard(c)

    def _refresh_frontier(self, cells: set[Vec2] | None = None) -> None:
        """Граница исследования: известный пол, у которого есть неизвестный сосед внутри круга карты."""
        if cells is None:
            self.frontier = set()
            cells = self.floor
            for c in cells:
                self._check_frontier(c)
            return
        touched: set[Vec2] = set()
        for c in cells:
            touched.add(c)
            touched.update((c[0] + dx, c[1] + dy) for dx, dy in STEPS)
        for c in touched:
            self._check_frontier(c)

    def refresh_dead(self, sources: set[Vec2] | None = None, force: bool = False) -> None:
        """Заливка тупиков: клетка с одним открытым соседом (неизвестное считается открытым)
        — тупик; заливаем, пока такие есть. Выход и граница не заливаются никогда, поэтому
        остаётся только то, что может вести к центру. Клетки с нашими мышами (sources) тоже
        не заливаются: иначе коридор от мыши до границы считался бы отростком.
        Пересчёт не чаще раза в dead_every ходов (или сразу, если мышь стоит в тупике)."""
        keep = (sources or set()) | self.frontier
        if not force and (not self._terrain_changed or self.turn - self._dead_turn < self.cfg.dead_every):
            return
        self._dead_turn = self.turn
        self._terrain_changed = False

        def passable(n: Vec2) -> bool:
            if self.is_known(n):
                return self.is_open(n)
            return self.in_disc(n)  # неизвестная клетка может оказаться проходом

        cand = [c for c in self.floor if self.is_open(c)]
        deg: dict[Vec2, int] = {}
        stack: list[Vec2] = []
        for c in cand:
            d = sum(1 for dx, dy in STEPS if passable((c[0] + dx, c[1] + dy)))
            deg[c] = d
            if d <= 1 and not self.is_exit_pad(c) and c not in keep:
                stack.append(c)
        dead: set[Vec2] = set()
        while stack:
            c = stack.pop()
            if c in dead:
                continue
            dead.add(c)
            for dx, dy in STEPS:
                n = (c[0] + dx, c[1] + dy)
                if n in deg and n not in dead:
                    deg[n] -= 1
                    if deg[n] <= 1 and not self.is_exit_pad(n) and n not in keep:
                        stack.append(n)
        self.dead = dead

    @property
    def expedition_turn(self) -> int:
        return self.turn - self.exp_start_turn

    @property
    def stalled(self) -> bool:
        """Застряли: давно не приближались к центру И давно не открывали новых клеток.
        Исследование лабиринта часто уводит от центра — это не застревание."""
        last = max(self.exp_best_turn, self.exp_explore_turn)
        return self.turn - last >= self.cfg.stall_turns

    # ------------------------------------------------------------------ balls
    def _roll(self, pos: Vec2, d: Vec2, steps: int) -> tuple[list[Vec2], Vec2, Vec2]:
        """Катит шар на steps клеток с отскоком от стен. Возвращает (клетки, позиция, направление)."""
        cells = [pos]
        cx, cy = pos
        dx, dy = d
        for _ in range(steps):
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in self.walls:
                dx, dy = -dx, -dy
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in self.walls:
                    break
            cx, cy = nx, ny
            cells.append((cx, cy))
        return cells, (cx, cy), (dx, dy)

    def _update_balls(self, state: dict[str, Any]) -> None:
        seen: list[Ball] = []
        for t in state.get("traps") or ():
            if not isinstance(t, dict) or str(t.get("type", "ball")) != "ball":
                continue
            p = pt(t.get("position"))
            d = DIRS.get(str(t.get("facing", "")).lower())
            if p is None or d is None:
                continue
            seen.append(Ball(p, d, bool(t.get("active", True)), self.turn))
            self.rails.add(p)
        # Призраки: шары, которые были видны раньше, а сейчас вне обзора.
        ghosts: list[Ball] = []
        seen_pos = {b.pos for b in seen}
        for b in self.balls:
            age = self.turn - b.turn
            if age <= 0 or age > self.cfg.ball_ghost_turns:
                continue
            _, p, d = self._roll(b.pos, b.facing, self.cfg.ball_speed * age)
            if p in seen_pos or any(manhattan(p, s) <= 1 for s in seen_pos):
                continue
            ghosts.append(b)
        self.balls = seen + ghosts
        for b in seen:
            cells, _, _ = self._roll(b.pos, b.facing, self.cfg.ball_speed * 2)
            for c in cells:
                if c not in self.rails:
                    self.rails.add(c)
        self._prev_sweeps = [s for s, _ in self.ball_sweeps()]

    def ball_sweeps(self) -> list[tuple[set[Vec2], bool]]:
        """Клетки, которые каждый шар пройдёт в этот ход (+1 клетка запаса на концах)."""
        out: list[tuple[set[Vec2], bool]] = []
        for b in self.balls:
            age = self.turn - b.turn
            start, d = b.pos, b.facing
            if age > 0:
                _, start, d = self._roll(b.pos, b.facing, self.cfg.ball_speed * age)
            cells, end, d2 = self._roll(start, d, self.cfg.ball_speed + 1)
            sweep = set(cells)
            sweep.add((start[0] - d[0], start[1] - d[1]))
            out.append((sweep, b.active or age > 0))
        return out

    # ------------------------------------------------------------------ persistence
    def maybe_save(self) -> None:
        if self._dirty and self.turn - self._last_save_turn >= 25:
            self.save()

    def save(self, force: bool = False) -> None:
        if not self.cfg.persist or self.persist_path is None or not (self._dirty or force):
            return
        data = {
            "version": 1,
            "size": self.size,
            "walls": sorted(self.walls),
            "floor": sorted(self.floor),
            "safe": sorted(self.safe),
            "hatches": sorted(self.hatches),
            "teleports": sorted(self.teleports),
            "rails": sorted(self.rails),
            "spawn_blocks": sorted(self.spawn_blocks),
            "spawns": self.spawns,
        }
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.persist_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self.persist_path)
            self._dirty = False
            self._last_save_turn = self.turn
        except OSError as exc:
            print(f"[scouts] save failed: {exc}", flush=True)

    def load(self) -> None:
        if not self.cfg.persist or self.persist_path is None or not self.persist_path.exists():
            return
        try:
            data = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[scouts] load failed: {exc}", flush=True)
            return

        def cells(key: str) -> set[Vec2]:
            return {(int(c[0]), int(c[1])) for c in data.get(key) or ()}

        self.size = int(data.get("size") or DEFAULT_SIZE)
        self.walls = cells("walls")
        self.floor = cells("floor")
        self.safe = cells("safe")
        self.hatches = cells("hatches")
        self.teleports = cells("teleports")
        self.rails = cells("rails")
        self.spawn_blocks = cells("spawn_blocks")
        self.spawns = [(int(s[0]), int(s[1])) for s in data.get("spawns") or ()]
        self._refresh_frontier()
        self._terrain_changed = True
        print(
            f"[scouts] loaded map memory: floor={len(self.floor)} safe={len(self.safe)} "
            f"hatches={len(self.hatches)} teleports={len(self.teleports)}",
            flush=True,
        )

    def neighbors(self, c: Vec2) -> list[Vec2]:
        return [(c[0] + dx, c[1] + dy) for dx, dy in STEPS]
