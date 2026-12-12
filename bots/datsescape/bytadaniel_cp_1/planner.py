"""Системный планировщик ходов для DatsEscape (v2).

Архитектура:
1. MapMemory — единая память карты отряда (клетки, стены, границы спавнов из moves[],
   динамические кулдауны стационарных ловушек N+6, история траекторий шаров на 2 хода,
   определение центра арены (500,500) или (0,0), история позиций для анти-осцилляции).
2. Двухфазная навигация (Micromouse Optimistic A* + Ring-Breaker Frontier BFS):
   - Фаза A: A* к целевой точке сквозь туман войны (известные=1.0, туман=1.18,
     штрафы за линии шаров, опасных врагов и недавние следы).
   - Фаза B: если A* упёрся в длинный кольцевой барьер (не приблизился к цели),
     BFS по открытым клеткам находит ближайший выход в неразведанную сторону
     с угловым разведением мышей (по часовой / против часовой от центра).
3. Координатор отряда — строгий приоритет выживания и доноса монет до центра:
   - Лечение от шаров (hp <= 75 -> heal 1, при hp <= 25 и >=2 сыра -> heal 2).
   - Умная оценка сумок/лута (игнор пустых сумок и уже надетой экипировки).
   - Ранняя эвакуация при coins >= 2 (или >=1 при низком HP / конце раунда).
   - Безопасный dash (только при строгом совпадении facing и без риска для монет).
   - Разрешение прохода сквозь союзников по коридору при строгом запрете общих конечных клеток.
"""

from __future__ import annotations

from collections import deque
import heapq
import json
import math
from pathlib import Path
from typing import Any

Vec2 = tuple[int, int]

DIRS: dict[str, Vec2] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
ORTHO_STEPS: tuple[Vec2, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
EQ_SINGULAR: dict[str, str] = {
    "boots": "boots",
    "belts": "belt",
    "armors": "armor",
    "caps": "cap",
}


def manhattan(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _pt(raw: Any) -> Vec2 | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


def _dir_name(dx: int, dy: int) -> str:
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "down" if dy >= 0 else "up"


def _pocket_counts(mouse: dict[str, Any]) -> tuple[int, int]:
    pocket = mouse.get("pocket") or {}
    if isinstance(pocket, dict):
        return int(pocket.get("coins", 0)), int(pocket.get("cheese", 0))
    return 0, 0


def _mouse_caps(mouse: dict[str, Any]) -> tuple[int, int]:
    eq = mouse.get("equipment") or {}
    has_belt = False
    if isinstance(eq, dict):
        has_belt = bool(eq.get("belt") or eq.get("belts"))
    elif isinstance(eq, list):
        has_belt = any("belt" in str(x).lower() for x in eq)
    bonus = 2 if has_belt else 0
    return 5 + bonus, 2 + bonus


def _equipment_role_score(eq_type: str, role: str) -> float:
    """Возвращает ценность типа экипировки с учётом тактической роли мыши."""
    r = role.upper()
    if "GUARD" in r:
        weights = {"armors": 38.0, "boots": 32.0, "caps": 22.0, "belts": 14.0}
    elif "CARR" in r or "LOOT" in r:
        weights = {"belts": 42.0, "caps": 30.0, "boots": 28.0, "armors": 18.0}
    else:
        # PATHFINDER / SCOUT: приоритет на скорость и страховку от скрытых ловушек в тумане
        weights = {"boots": 36.0, "caps": 32.0, "armors": 16.0, "belts": 14.0}
    return weights.get(eq_type, 16.0)


def _bag_value(raw: dict[str, Any], eq_map: dict[str, Any], need_cheese: bool, role: str = "") -> float:
    """Оценивает реальную полезность содержимого мешка для конкретной мыши и её роли."""
    coins = int(raw.get("coins", 0) or 0)
    cheese = int(raw.get("cheese", 0) or 0)
    score = coins * 30.0
    if need_cheese and cheese > 0:
        score += min(cheese, 2) * 10.0
    for singular, plural in (("boots", "boots"), ("cap", "caps"), ("armor", "armors"), ("belt", "belts")):
        if int(raw.get(singular, 0) or 0) > 0 and int(eq_map.get(singular, 0) or 0) <= 0:
            score += _equipment_role_score(plural, role) * 0.75
    return score


class MapMemory:
    """Единая память карты и состояния отряда в пределах одного раунда."""

    def __init__(self) -> None:
        self.round_id: str = ""
        self.cells: set[Vec2] = set()
        self.walls: set[Vec2] = set()
        self.verified_safe: set[Vec2] = set()
        self.highway_cells: set[Vec2] = set()
        self.best_progress_cell: Vec2 | None = None
        self.spawn_origin: Vec2 | None = None
        self.known_traps: dict[Vec2, int] = {}
        self.known_pits: dict[Vec2, int] = {}
        self.known_teleports: dict[Vec2, int] = {}
        self.teleport_outcomes: dict[Vec2, list[Vec2]] = {}
        self.coins: dict[Vec2, int] = {}
        self.cheese: dict[Vec2, int] = {}
        self.equipment: dict[Vec2, tuple[str, dict[str, Any]]] = {}
        self.exit_pos: Vec2 = (0, 0)
        self.exit_cells: set[Vec2] = set()
        self.last_pos: dict[str, Vec2] = {}
        self.stuck_turns: dict[str, int] = {}
        self.best_dist_seen: dict[str, int] = {}
        self.no_progress_turns: dict[str, int] = {}
        self.recent_trail: dict[str, deque[Vec2]] = {}
        self.last_goal: dict[str, Vec2] = {}
        self.locked_goal: dict[str, tuple[Vec2, int]] = {}
        self.failed_targets: dict[str, dict[Vec2, int]] = {}
        self.last_sent_paths: dict[str, list[Vec2]] = {}
        self.recent_balls: list[tuple[Vec2, Vec2, int]] = []
        self.ball_lanes: set[Vec2] = set()
        self.mouse_orbit_sign: dict[str, int] = {}
        self.prev_allies: dict[str, dict[str, Any]] = {}
        self.recalled_ids: set[str] = set()
        self.exit_route_ready: bool = False
        self.generation: int = 1
        self.gen_peak_mice: int = 0
        self.mouse_roles: dict[str, str] = {}

    def hydrate_from_jsonl(self, log_path: Path, target_round_id: str) -> int:
        """Восстанавливает карту, ямы, телепорты и магистраль из лога раунда при рестарте бота."""
        restored = 0
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        frame = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if str(frame.get("roundId", "")) != target_round_id:
                        continue
                    self.update(frame)
                    bp = frame.get("bot_paths")
                    if isinstance(bp, dict):
                        for mid, pts in bp.items():
                            if isinstance(pts, list) and len(pts) >= 2:
                                parsed = [_pt(p) for p in pts[1:]]
                                clean = [p for p in parsed if p is not None]
                                if clean:
                                    self.last_sent_paths[str(mid)] = clean
                    restored += 1
        except OSError:
            return 0
        return restored

    def _record_ball_lane(self, pos: Vec2, direction: Vec2 | None) -> None:
        """Запоминает коридор (рельсу) движения шара до ближайших стен."""
        self.ball_lanes.add(pos)
        axes: list[Vec2] = []
        if direction is not None and direction != (0, 0):
            axes = [direction, (-direction[0], -direction[1])]
        else:
            # Выбираем ось(и), где по сторонам нет немедленной стены
            if (pos[0] + 1, pos[1]) not in self.walls or (pos[0] - 1, pos[1]) not in self.walls:
                axes.extend([(1, 0), (-1, 0)])
            if (pos[0], pos[1] + 1) not in self.walls or (pos[0], pos[1] - 1) not in self.walls:
                axes.extend([(0, 1), (0, -1)])
        for dx, dy in axes:
            for step in range(1, 20):
                cell = (pos[0] + dx * step, pos[1] + dy * step)
                if cell in self.walls:
                    break
                self.ball_lanes.add(cell)

    def update(self, state: dict[str, Any]) -> None:
        rid = str(state.get("roundId", ""))
        turn_no = int(state.get("turnNo") or 0)
        if rid and rid != self.round_id:
            self.round_id = rid
            self.cells.clear()
            self.walls.clear()
            self.verified_safe.clear()
            self.highway_cells.clear()
            self.best_progress_cell = None
            self.spawn_origin = None
            self.known_traps.clear()
            self.known_pits.clear()
            self.known_teleports.clear()
            self.teleport_outcomes.clear()
            self.coins.clear()
            self.cheese.clear()
            self.equipment.clear()
            self.exit_pos = (0, 0)
            self.exit_cells.clear()
            self.last_pos.clear()
            self.stuck_turns.clear()
            self.best_dist_seen.clear()
            self.no_progress_turns.clear()
            self.recent_trail.clear()
            self.last_goal.clear()
            self.locked_goal.clear()
            self.failed_targets.clear()
            self.last_sent_paths.clear()
            self.recent_balls.clear()
            self.ball_lanes.clear()
            self.mouse_orbit_sign.clear()
            self.prev_allies.clear()
            self.recalled_ids.clear()
            self.exit_route_ready = False
            self.generation = 1
            self.gen_peak_mice = 0
            self.mouse_roles.clear()

        # Фиксируем стены, границы спавнов и ловушки из moves[] предыдущего хода
        cur_mouse_pos_by_id = {
            str(m.get("id", "")): _pt(m.get("position"))
            for m in (state.get("mice") or ())
            if m.get("id") and m.get("position")
        }
        for mv in state.get("moves") or ():
            if not isinstance(mv, dict):
                continue
            reason = str(mv.get("reason", ""))
            mid = str(mv.get("mouseId", ""))
            steps = int(mv.get("steps") or 0)
            prev_path = self.last_sent_paths.get(mid) or []
            if reason in ("wall", "spawn"):
                if 0 <= steps < len(prev_path):
                    blocked = prev_path[steps]
                    self.walls.add(blocked)
                    self.cells.discard(blocked)
                    self.highway_cells.discard(blocked)
            elif reason in ("trap", "teleport"):
                idx = min(max(0, steps - 1), len(prev_path) - 1) if prev_path else -1
                trap_pt = _pt(mv.get("position")) or (prev_path[idx] if idx >= 0 else None)
                if trap_pt is not None:
                    self.known_traps[trap_pt] = turn_no
                    if reason == "teleport":
                        self.known_teleports[trap_pt] = turn_no
                        dst_pt = cur_mouse_pos_by_id.get(mid)
                        if dst_pt is not None and dst_pt != trap_pt:
                            self.teleport_outcomes.setdefault(trap_pt, []).append(dst_pt)
                    else:
                        self.known_pits[trap_pt] = turn_no
                    self.verified_safe.discard(trap_pt)
                    self.highway_cells.discard(trap_pt)
                    if idx > 0:
                        for safe_pt in prev_path[:idx]:
                            if safe_pt != trap_pt and safe_pt not in self.known_traps:
                                self.verified_safe.add(safe_pt)
            else:
                for safe_pt in prev_path[:steps]:
                    if safe_pt not in self.known_traps and safe_pt not in self.walls:
                        self.verified_safe.add(safe_pt)

        visible_cells: set[Vec2] = set()
        for raw in state.get("cells") or ():
            p = _pt(raw)
            if p is not None:
                visible_cells.add(p)
                self.cells.add(p)

        for raw in state.get("walls") or ():
            p = _pt(raw)
            if p is not None:
                self.walls.add(p)
                self.cells.discard(p)
                self.verified_safe.discard(p)

        cur_ally_ids: set[str] = set()
        for m in state.get("mice") or ():
            mid = str(m.get("id", ""))
            mp = _pt(m.get("position"))
            if mid:
                cur_ally_ids.add(mid)
            if mp is not None and mp not in self.known_traps and mp not in self.walls:
                self.verified_safe.add(mp)

        # Очищаем устаревший лут в текущей видимой области перед обновлением
        for c in visible_cells:
            self.coins.pop(c, None)
            self.cheese.pop(c, None)
            self.equipment.pop(c, None)

        # Если союзная мышь погибла вне зоны эвакуации — запоминаем выпавший с неё мешок с лутом
        # (при recall: true лут уничтожается и мешок не выпадает, поэтому отозванных пропускаем)
        for prev_id, prev_info in self.prev_allies.items():
            if prev_id in cur_ally_ids:
                continue
            if prev_id in self.recalled_ids:
                self.recalled_ids.discard(prev_id)
                continue
            drop_pos = prev_info.get("pos")
            if drop_pos is None or drop_pos in self.exit_cells or drop_pos in visible_cells:
                continue
            bag_payload = prev_info.get("bag") or {}
            if any(int(v or 0) > 0 for v in bag_payload.values()):
                self.equipment[drop_pos] = ("bags", {"position": list(drop_pos), **bag_payload})

        # Отслеживаем поколения (если отряд возродился после полного исчезновения или массового респавна)
        cur_positions = {str(m.get("id", "")): _pt(m.get("position")) for m in (state.get("mice") or ()) if m.get("id") and m.get("position")}
        if cur_positions and turn_no > 5:
            if not self.prev_allies:
                self.generation += 1
                self.gen_peak_mice = len(cur_positions)
                self.spawn_origin = next(iter(cur_positions.values()))
                self.best_dist_seen.clear()
                self.no_progress_turns.clear()
            else:
                common_ids = set(cur_positions) & set(self.prev_allies)
                if common_ids:
                    min_jump = min(
                        manhattan(cur_positions[mid], self.prev_allies[mid]["pos"])
                        for mid in common_ids
                        if cur_positions[mid] is not None and self.prev_allies[mid].get("pos") is not None
                    )
                    if min_jump > 30:
                        self.generation += 1
                        self.gen_peak_mice = len(cur_positions)
                        self.spawn_origin = next(iter(cur_positions.values()))
                        self.best_dist_seen.clear()
                        self.no_progress_turns.clear()
        self.gen_peak_mice = max(self.gen_peak_mice, len(cur_positions))

        next_allies: dict[str, dict[str, Any]] = {}
        for m in state.get("mice") or ():
            mid = str(m.get("id", ""))
            mp = _pt(m.get("position"))
            if not mid or mp is None:
                continue
            c_cnt, ch_cnt = _pocket_counts(m)
            eq = m.get("equipment") if isinstance(m.get("equipment"), dict) else {}
            next_allies[mid] = {
                "pos": mp,
                "bag": {
                    "coins": c_cnt,
                    "cheese": ch_cnt,
                    "boots": int(eq.get("boots", 0) or 0),
                    "belt": int(eq.get("belt", 0) or 0),
                    "armor": int(eq.get("armor", 0) or 0),
                    "cap": int(eq.get("cap", 0) or 0),
                },
            }
        self.prev_allies = next_allies

        for raw in state.get("coins") or ():
            p = _pt(raw)
            if p is not None:
                amt = int(raw[2]) if len(raw) >= 3 else 1
                self.coins[p] = amt

        for raw in state.get("cheese") or ():
            p = _pt(raw)
            if p is not None:
                amt = int(raw[2]) if len(raw) >= 3 else 1
                self.cheese[p] = amt

        for eq_key in ("boots", "belts", "armors", "caps", "bags"):
            for raw in state.get(eq_key) or ():
                if isinstance(raw, dict):
                    p = _pt(raw.get("position"))
                    if p is not None:
                        self.equipment[p] = (eq_key, raw)
                else:
                    p = _pt(raw)
                    if p is not None:
                        self.equipment[p] = (eq_key, {})

        for ev in state.get("trapEvents") or ():
            if isinstance(ev, dict):
                p = _pt(ev.get("position"))
                ttype = str(ev.get("type", "")).lower()
                if ttype == "ball":
                    if p is not None:
                        self._record_ball_lane(p, None)
                    continue
            else:
                p = _pt(ev)
                ttype = "trap"
            if p is not None:
                self.known_traps[p] = turn_no
                if ttype == "teleport":
                    self.known_teleports[p] = turn_no
                else:
                    self.known_pits[p] = turn_no
                self.verified_safe.discard(p)
                self.highway_cells.discard(p)

        # 1) Читаем явные клетки выхода / размер карты, если сервер их прислал
        explicit_exits: set[Vec2] = set()
        for ex_key in ("evacuationCells", "evacuation", "exitCells", "exits", "exit"):
            raw_ex = state.get(ex_key)
            if isinstance(raw_ex, list):
                if len(raw_ex) == 2 and all(isinstance(v, (int, float)) for v in raw_ex):
                    explicit_exits.add((int(raw_ex[0]), int(raw_ex[1])))
                else:
                    for item in raw_ex:
                        p = _pt(item.get("position") if isinstance(item, dict) else item)
                        if p is not None:
                            explicit_exits.add(p)
            elif isinstance(raw_ex, dict):
                p = _pt(raw_ex.get("position"))
                if p is not None:
                    explicit_exits.add(p)
        if explicit_exits:
            self.exit_cells = explicit_exits
            xs = [c[0] for c in explicit_exits]
            ys = [c[1] for c in explicit_exits]
            self.exit_pos = (sum(xs) // len(xs), sum(ys) // len(ys))
        else:
            map_size = _pt(state.get("mapSize") or state.get("arenaSize") or state.get("size"))
            if map_size is not None and map_size[0] > 10 and map_size[1] > 10:
                self.exit_pos = (map_size[0] // 2, map_size[1] // 2)
            else:
                sample_pts = self.cells or self.walls
                if sample_pts:
                    has_neg = any(x < 0 or y < 0 for x, y in sample_pts)
                    if has_neg:
                        self.exit_pos = (0, 0)
                    elif any(x > 100 or y > 100 for x, y in sample_pts):
                        # Боевая карта ~900x900 -> центр около (450, 450)
                        self.exit_pos = (450, 450)
                    else:
                        self.exit_pos = (0, 0)
            # Площадка эвакуации 5x5 вокруг центра (или 1x1 на локальном клоне)
            if self.exit_pos == (0, 0):
                self.exit_cells = {(0, 0)}
            else:
                ex, ey = self.exit_pos
                self.exit_cells = {(ex + dx, ey + dy) for dx in range(-2, 3) for dy in range(-2, 3)}

        # Присваиваем мышам фиксированное направление обхода кольца (+1 / -1)
        for idx, m in enumerate(state.get("mice") or ()):
            mid = str(m.get("id", ""))
            mp = _pt(m.get("position"))
            if mid and mid not in self.mouse_orbit_sign:
                self.mouse_orbit_sign[mid] = 1 if (idx % 2 == 0) else -1
            if self.spawn_origin is None and mp is not None:
                self.spawn_origin = mp

        # Обновляем якорь ближайшего прорыва и магистраль от спавна/тыла по связной компоненте к центру
        anchor_start = self.spawn_origin
        if anchor_start is None and cur_mouse_pos_by_id:
            anchor_start = max(cur_mouse_pos_by_id.values(), key=lambda c: manhattan(c, self.exit_pos))
        safe_candidates = [c for c in (self.verified_safe or self.cells) if c not in self.walls and c not in self.known_traps]
        if safe_candidates:
            best_c = min(safe_candidates, key=lambda c: manhattan(c, self.exit_pos))
            if self.best_progress_cell is None or manhattan(best_c, self.exit_pos) <= manhattan(self.best_progress_cell, self.exit_pos):
                if best_c != self.best_progress_cell or turn_no % 5 == 0:
                    self.best_progress_cell = best_c
                    if anchor_start is not None and anchor_start != best_c:
                        unverified_pens = {c: 0.5 for c in self.cells if c not in self.verified_safe}
                        spine = bfs_known_path(
                            anchor_start,
                            best_c,
                            self.walls,
                            set(self.known_traps),
                            self.cells,
                            penalties=unverified_pens,
                            max_expansions=6000,
                        )
                        if spine:
                            self.highway_cells.add(anchor_start)
                            self.highway_cells.update(spine)
        for p in cur_mouse_pos_by_id.values():
            if self.best_progress_cell is not None and manhattan(p, self.exit_pos) <= manhattan(self.best_progress_cell, self.exit_pos) + 3:
                if p not in self.known_traps and p not in self.walls:
                    self.highway_cells.add(p)

        # Проверяем, проложен ли уже полный известный путь до зоны эвакуации 5x5
        known_exits = self.exit_cells & self.cells
        if known_exits and (not self.exit_route_ready or turn_no % 6 == 0):
            probe_start = (
                min(cur_mouse_pos_by_id.values(), key=lambda c: manhattan(c, self.exit_pos))
                if cur_mouse_pos_by_id
                else self.best_progress_cell
            )
            if probe_start is not None:
                target_ex = min(known_exits, key=lambda c: manhattan(probe_start, c))
                if probe_start == target_ex:
                    self.exit_route_ready = True
                    self.highway_cells.add(target_ex)
                else:
                    route = bfs_known_path(
                        probe_start,
                        target_ex,
                        self.walls,
                        set(self.known_pits) | set(self.known_teleports),
                        self.cells,
                        max_expansions=6500,
                    )
                    if route and route[-1] in self.exit_cells:
                        self.exit_route_ready = True
                        self.highway_cells.update(route)


def _ball_danger_zones(state: dict[str, Any], memory: MapMemory) -> tuple[set[Vec2], set[Vec2]]:
    """Возвращает (жёсткий запрет текущего хода, мягкий штраф на следующий ход/буфер)."""
    hard: set[Vec2] = set()
    soft: set[Vec2] = set()
    wset = memory.walls
    turn_no = int(state.get("turnNo") or 0)
    visible_balls: list[tuple[Vec2, Vec2, int]] = []

    def _trace(pos: Vec2, d: Vec2, hard_steps: int, soft_steps: int) -> None:
        cx, cy = pos
        dx, dy = d
        hard.add(pos)
        for step in range(1, hard_steps + soft_steps + 1):
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in wset:
                dx, dy = -dx, -dy
                nx, ny = cx + dx, cy + dy
            cx, cy = nx, ny
            if step <= hard_steps:
                hard.add((cx, cy))
            else:
                soft.add((cx, cy))

    for t in state.get("traps") or ():
        if isinstance(t, dict):
            pos = _pt(t.get("position") or t.get("pos"))
            if pos is None:
                continue
            d = _pt(t.get("direction") or t.get("dir"))
            if d is None and t.get("facing"):
                d = DIRS.get(str(t.get("facing")).lower())
            if d is not None:
                visible_balls.append((pos, d, turn_no))
                memory._record_ball_lane(pos, d)
                _trace(pos, d, hard_steps=6, soft_steps=6)
            else:
                hard.add(pos)
        else:
            p = _pt(t)
            if p is not None:
                hard.add(p)

    # Экстраполируем шары, скрывшиеся из обзора 1 ход назад (скорость шара = 6 кл/ход)
    for bpos, bd, bturn in memory.recent_balls:
        if turn_no - bturn == 1:
            nx, ny = bpos[0], bpos[1]
            dx, dy = bd
            for _ in range(6):
                tx, ty = nx + dx, ny + dy
                if (tx, ty) in wset:
                    dx, dy = -dx, -dy
                    tx, ty = nx + dx, ny + dy
                nx, ny = tx, ty
            _trace((nx, ny), (dx, dy), hard_steps=6, soft_steps=3)

    memory.recent_balls = visible_balls
    return hard, soft


def bfs_known_path(
    start: Vec2,
    goal: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    penalties: dict[Vec2, float] | None = None,
    max_expansions: int = 8000,
) -> list[Vec2]:
    """Ищет кратчайший путь от start к goal (или ближайшей точке) по известным клеткам."""
    if start == goal:
        return []
    pens = penalties or {}
    heap: list[tuple[float, float, Vec2]] = [(float(manhattan(start, goal)), 0.0, start)]
    g_score: dict[Vec2, float] = {start: 0.0}
    parent: dict[Vec2, Vec2 | None] = {start: None}
    best_node = start
    best_dist = manhattan(start, goal)
    expansions = 0

    while heap and expansions < max_expansions:
        _, cur_g, cur = heapq.heappop(heap)
        if cur_g > g_score.get(cur, float("inf")):
            continue
        expansions += 1
        d = manhattan(cur, goal)
        if d < best_dist:
            best_dist = d
            best_node = cur
        if cur == goal:
            best_node = goal
            break
        for dx, dy in ORTHO_STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in walls or nxt in avoid:
                continue
            if known_cells and nxt not in known_cells and cur not in known_cells:
                continue
            ng = cur_g + 1.0 + pens.get(nxt, 0.0)
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + manhattan(nxt, goal), ng, nxt))

    if best_node == start:
        return []
    path: list[Vec2] = []
    cur: Vec2 | None = best_node
    while cur is not None and cur != start:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


# Обратная совместимость имени для тестов/внешних импортов
def bfs_next_path(
    start: Vec2,
    goal: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    max_expansions: int = 8000,
) -> list[Vec2]:
    return bfs_known_path(start, goal, walls, avoid, known_cells, max_expansions=max_expansions)


def astar_optimistic_path(
    start: Vec2,
    goal: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    penalties: dict[Vec2, float] | None = None,
    safe_cells: set[Vec2] | None = None,
    highway_cells: set[Vec2] | None = None,
    max_expansions: int = 5000,
) -> tuple[list[Vec2], bool, int]:
    """Optimistic A*: магистраль=0.58, безопасные тропы=0.72, открытая=1.0, туман=1.22."""
    start_h = manhattan(start, goal)
    if start == goal:
        return [], True, 0
    pens = penalties or {}
    safe = safe_cells or set()
    highway = highway_cells or set()
    heap: list[tuple[float, float, Vec2]] = [(float(start_h), 0.0, start)]
    g_score: dict[Vec2, float] = {start: 0.0}
    parent: dict[Vec2, Vec2 | None] = {start: None}
    best_node = start
    best_h = start_h
    expansions = 0

    while heap and expansions < max_expansions:
        _, cur_g, cur = heapq.heappop(heap)
        if cur_g > g_score.get(cur, float("inf")):
            continue
        expansions += 1
        h_cur = manhattan(cur, goal)
        if h_cur < best_h:
            best_h = h_cur
            best_node = cur
        if cur == goal:
            best_node = goal
            best_h = 0
            break
        for dx, dy in ORTHO_STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in walls or nxt in avoid:
                continue
            if nxt in highway:
                step_cost = 0.58
            elif nxt in safe:
                step_cost = 0.72
            elif not known_cells or nxt in known_cells:
                step_cost = 1.0
            else:
                step_cost = 1.22
            step_cost += pens.get(nxt, 0.0)
            ng = cur_g + step_cost
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + manhattan(nxt, goal) * 0.85, ng, nxt))

    if best_node == start:
        return [], False, start_h
    path: list[Vec2] = []
    cur: Vec2 | None = best_node
    while cur is not None and cur != start:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path, (best_node == goal), best_h


def bfs_ring_breaker_frontier(
    start: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    exit_pos: Vec2,
    claimed_targets: set[Vec2],
    orbit_sign: int = 1,
    blocked_targets: set[Vec2] | None = None,
    max_expansions: int = 16000,
) -> list[Vec2]:
    """Фаза B (прорыв кольцевой стены): бежит только по открытым клеткам к границе тумана,
    используя orbit_sign (+1/-1) чтобы разные мыши обходили стену в разные стороны."""
    q: deque[tuple[Vec2, int]] = deque([(start, 0)])
    parent: dict[Vec2, Vec2 | None] = {start: None}
    candidates: list[tuple[float, Vec2]] = []
    blocked = blocked_targets or set()
    expansions = 0

    vx = start[0] - exit_pos[0]
    vy = start[1] - exit_pos[1]
    base_ang = math.atan2(vy, vx)

    while q and expansions < max_expansions:
        cur, dist = q.popleft()
        expansions += 1
        for dx, dy in ORTHO_STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in parent or nxt in walls or nxt in avoid:
                continue
            if nxt not in known_cells:
                if nxt not in claimed_targets and nxt not in blocked:
                    # Не выбираем тупиковые карманы шириной 1 клетка, если вокруг уже все заблокировано стеной
                    open_nbs = sum(
                        1
                        for sx, sy in ORTHO_STEPS
                        if (nxt[0] + sx, nxt[1] + sy) not in walls
                    )
                    if open_nbs == 0:
                        parent[nxt] = cur
                        continue
                    d_exit = manhattan(nxt, exit_pos)
                    ang = math.atan2(nxt[1] - exit_pos[1], nxt[0] - exit_pos[0])
                    # Угловой сдвиг по/против часовой стрелки для параллельной разведки ворот кольца
                    ang_delta = (ang - base_ang + math.pi) % (2 * math.pi) - math.pi
                    orbit_bonus = orbit_sign * ang_delta * 18.0
                    # Бонус за свежий объёмный туман (больше неизвестных соседей вокруг)
                    fog_nbs = sum(
                        1
                        for sx, sy in ORTHO_STEPS
                        if (nxt[0] + sx, nxt[1] + sy) not in known_cells and (nxt[0] + sx, nxt[1] + sy) not in walls
                    )
                    score = dist * 0.50 + d_exit * 1.40 - orbit_bonus - fog_nbs * 4.0
                    candidates.append((score, nxt))
                parent[nxt] = cur
                continue
            parent[nxt] = cur
            q.append((nxt, dist + 1))

    if not candidates:
        return []
    candidates.sort(key=lambda x: x[0])
    target = candidates[0][1]
    claimed_targets.add(target)
    path: list[Vec2] = []
    cur: Vec2 | None = target
    while cur is not None and cur != start:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


def _select_nav_target(pos: Vec2, memory: MapMemory) -> Vec2:
    """Выбирает цель движения к центру: если старое поколение уже пробурило глубокий прорыв (best_progress_cell),
    новому отряду выгоднее дойти по кольцу/магистрали до этого бурения и продолжить его, чем начинать с нуля."""
    if memory.exit_route_ready or memory.best_progress_cell is None:
        return memory.exit_pos
    drill = memory.best_progress_cell
    cur_d = manhattan(pos, memory.exit_pos)
    drill_d = manhattan(drill, memory.exit_pos)
    if drill_d >= cur_d - 25 or manhattan(pos, drill) <= 12:
        return memory.exit_pos
    connect_cost = manhattan(pos, drill) * 0.60 + drill_d
    if drill_d <= 210 or connect_cost <= cur_d * 1.15:
        return drill
    return memory.exit_pos


def _choose_inward_path(
    pos: Vec2,
    mid: str,
    memory: MapMemory,
    hard_avoid: set[Vec2],
    penalties: dict[Vec2, float],
    claimed_targets: set[Vec2],
    blocked_targets: set[Vec2],
    turn_no: int = 0,
    force_frontier: bool = False,
) -> list[Vec2]:
    """Двухфазный навигатор: A* по кольцу/магистрали к старому бурению или центру -> стабилизированный Ring-Breaker Frontier."""
    nav_target = _select_nav_target(pos, memory)

    # Проверяем сохранённую цель фронтира, чтобы мыши не срывались в пинг-понг каждый ход
    locked = memory.locked_goal.get(mid)
    if (
        not force_frontier
        and locked is not None
        and locked[1] > turn_no
        and locked[0] not in memory.walls
        and locked[0] not in hard_avoid
        and locked[0] not in blocked_targets
        and locked[0] not in claimed_targets
        and locked[0] not in memory.cells
        and locked[0] != pos
    ):
        locked_path = bfs_known_path(
            pos,
            locked[0],
            memory.walls,
            hard_avoid,
            memory.cells,
            penalties=penalties,
        )
        if locked_path:
            claimed_targets.add(locked[0])
            return locked_path
    elif locked is not None and (locked[1] <= turn_no or locked[0] in memory.cells or locked[0] in memory.walls):
        memory.locked_goal.pop(mid, None)

    if not force_frontier:
        path, reached, best_h = astar_optimistic_path(
            pos,
            nav_target,
            memory.walls,
            hard_avoid | blocked_targets,
            memory.cells,
            penalties=penalties,
            safe_cells=memory.verified_safe,
            highway_cells=memory.highway_cells,
        )
        start_h = manhattan(pos, nav_target)
        # Используем A*, только если дошли до цели или реально вышли в новый туман (не возвращаемся в уже открытый тупиковый карман)
        reaches_new_fog = bool(path) and (path[-1] in memory.exit_cells or path[-1] not in memory.cells or nav_target != memory.exit_pos)
        if reached or (path and best_h <= start_h - 4 and reaches_new_fog):
            return path

    # Фаза B: мышь упёрлась в длинную стену кольца или зациклилась — ищем ворота и фиксируем цель на 12 ходов
    frontier = bfs_ring_breaker_frontier(
        pos,
        memory.walls,
        hard_avoid,
        memory.cells,
        nav_target,
        claimed_targets,
        orbit_sign=memory.mouse_orbit_sign.get(mid, 1),
        blocked_targets=blocked_targets,
    )
    if frontier:
        memory.locked_goal[mid] = (frontier[-1], turn_no + 12)
        return frontier

    # Последний резерв: любой шаг к цели даже без прогресса по манхэттену
    path, _, _ = astar_optimistic_path(
        pos,
        nav_target,
        memory.walls,
        hard_avoid,
        memory.cells,
        penalties=penalties,
        safe_cells=memory.verified_safe,
        highway_cells=memory.highway_cells,
    )
    return path


def _compute_role_profiles(
    ordered_mice: list[dict[str, Any]],
    memory: MapMemory,
    turn_no: int,
) -> dict[str, tuple[str, dict[str, float]]]:
    """Двухфазно распределяет роли: пока путь к центру не проложен — все ищут выход; затем командный сбор и конвой."""
    profiles: dict[str, tuple[str, dict[str, float]]] = {}
    if not ordered_mice:
        return profiles

    # Фаза 1: путь до зоны эвакуации ещё не проложен — У ВСЕХ ТОЛЬКО ОДНА РОЛЬ: поиск пути к центру!
    if not memory.exit_route_ready:
        for m in ordered_mice:
            mid = str(m.get("id", ""))
            w = {"explore": 1.35, "loot": 0.0, "evac": 0.0, "guard": 0.0}
            profiles[mid] = ("PATHFINDER", w)
        return profiles

    # Фаза 2: путь до центра проложен — распределяем роли для командного сбора и конвоя лута!
    scored: list[tuple[str, int, dict[str, float], int]] = []
    for idx, m in enumerate(ordered_mice):
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position")) or (0, 0)
        coins, _ = _pocket_counts(m)
        hp = int(m.get("hp", 100))
        coin_cap, _ = _mouse_caps(m)
        eq = m.get("equipment") if isinstance(m.get("equipment"), dict) else {}
        fill = coins / max(1, coin_cap)
        dist = manhattan(pos, memory.exit_pos)

        base_names = ["PATHFINDER", "SCOUT", "GUARDIAN", "CARRIER"]
        slot = idx % 4
        if memory.generation >= 2 and slot == 2:
            slot = 3  # во 2+ поколении больше носильщиков, но минимум 1 лидер остаётся

        w = {
            "explore": 1.15 if slot == 0 else (1.02 if slot == 1 else (0.45 if slot == 2 else 0.35)),
            "loot": 0.25 if slot == 0 else (0.45 if slot == 1 else (0.40 if slot == 2 else 1.05)),
            "evac": 0.10,
            "guard": 1.08 if (slot == 2 or int(eq.get("armor", 0) or 0) > 0) else 0.15,
        }
        w["evac"] += fill * 1.15
        if coins > 0 and dist <= 65:
            w["evac"] += 0.60
        if coins > 0 and (hp <= 60 or turn_no >= 760):
            w["evac"] += 0.75
        if fill > 0.0:
            w["loot"] += (1.0 - min(1.0, fill)) * 0.35
        if int(eq.get("armor", 0) or 0) > 0 and fill < 0.6 and hp >= 80:
            w["guard"] += 0.45
        if hp < 75 and slot == 2:
            w["guard"] *= 0.45

        scored.append((mid, idx, w, dist - (10 if int(eq.get("boots", 0) or 0) > 0 else 0)))

    # Инвариант отряда: хотя бы одна боеспособная мышь (при >=2 мышах) ведёт прорыв магистрали к центру
    leader_id: str | None = None
    if len(scored) >= 2:
        leader_candidates = [
            item for item in scored
            if item[2]["evac"] < 1.35  # не забираем полностью забитых при смерти у самого выхода
        ] or scored
        leader = min(leader_candidates, key=lambda x: x[3])
        leader[2]["explore"] = max(leader[2]["explore"], 1.30)
        leader_id = leader[0]
    elif scored:
        leader_id = scored[0][0]

    # Присваиваем основное имя (или гибрид при смешении условий в бою/походе)
    for mid, idx, w, _ in scored:
        m_src = ordered_mice[idx]
        m_coins, _ = _pocket_counts(m_src)
        m_hp = int(m_src.get("hp", 100))
        items = sorted(w.items(), key=lambda kv: kv[1], reverse=True)
        top_k, top_v = items[0]
        sec_k, sec_v = items[1]
        key_to_role = {
            "explore": "PATHFINDER" if mid == leader_id else "SCOUT",
            "loot": "CARRIER",
            "evac": "CARRIER",
            "guard": "GUARDIAN",
        }
        primary = key_to_role[top_k]
        is_mixed = m_coins > 0 or m_hp < 85 or manhattan(_pt(m_src.get("position")) or (0, 0), memory.exit_pos) <= 65
        if is_mixed and top_v - sec_v <= 0.22 and sec_v >= 0.65 and primary != key_to_role[sec_k]:
            short = {"explore": "PATH", "loot": "LOOT", "evac": "CARRY", "guard": "GUARD"}
            role_label = f"{primary[:4]}+{short[sec_k]}"
        else:
            role_label = primary
        profiles[mid] = (role_label, w)

    return profiles


def _trim_path_for_loot(
    step_path: list[Vec2],
    coins: int,
    cheese: int,
    coin_cap: int,
    cheese_cap: int,
    eq_map: dict[str, Any],
    memory: MapMemory,
    blocked_cells: set[Vec2],
) -> list[Vec2]:
    """Останавливает мышь ровно на первой полезной клетке с лутом вдоль шага, т.к. подбор срабатывает только в конце path."""
    if not step_path:
        return step_path
    need_cheese = cheese < cheese_cap
    for idx, cell in enumerate(step_path):
        if cell in blocked_cells:
            continue
        has_useful = False
        if coins < coin_cap and cell in memory.coins:
            has_useful = True
        elif need_cheese and cell in memory.cheese:
            has_useful = True
        elif cell in memory.equipment:
            eq_type, raw_eq = memory.equipment[cell]
            if eq_type == "bags":
                if _bag_value(raw_eq, eq_map, need_cheese) > 0 and (
                    (coins < coin_cap and int(raw_eq.get("coins", 0) or 0) > 0)
                    or (need_cheese and int(raw_eq.get("cheese", 0) or 0) > 0)
                    or any(
                        int(raw_eq.get(k, 0) or 0) > 0 and int(eq_map.get(k, 0) or 0) <= 0
                        for k in ("boots", "cap", "armor", "belt")
                    )
                ):
                    has_useful = True
            else:
                sing = EQ_SINGULAR.get(eq_type)
                if sing and int(eq_map.get(sing, 0) or 0) <= 0:
                    has_useful = True
        if has_useful:
            return step_path[: idx + 1]
    return step_path


def _raw_dash_damage(enemy: dict[str, Any], stop_cell: Vec2) -> int:
    """Базовый урон по цели с stop_cell без учёта armor (20 спереди, 30 сбоку, 50 в спину)."""
    ep = _pt(enemy.get("position")) or stop_cell
    e_facing = DIRS.get(str(enemy.get("facing", "")).lower())
    if e_facing is None:
        return 20
    ax, ay = ep[0] - stop_cell[0], ep[1] - stop_cell[1]
    dot = ax * e_facing[0] + ay * e_facing[1]
    if dot > 0:
        return 50
    if dot < 0:
        return 20
    return 30


def _expected_dash_damage(attacker_pos: Vec2, enemy: dict[str, Any], stop_cell: Vec2) -> int:
    """Минимальный урон по цели при ударе с stop_cell с учётом facing врага и armor."""
    eq = enemy.get("equipment") or {}
    if isinstance(eq, dict) and int(eq.get("armor", 0) or 0) > 0:
        return 0
    return _raw_dash_damage(enemy, stop_cell)


def _plan_gang_dashes(
    ordered_mice: list[dict[str, Any]],
    enemies: list[dict[str, Any]],
    memory: MapMemory,
    hard_avoid: set[Vec2],
    enemy_positions: set[Vec2],
    role_profiles: dict[str, tuple[str, dict[str, float]]],
) -> dict[str, tuple[str, list[Vec2], Vec2, bool]]:
    """Планирует синхронный фокус-рывок толпой по одинокому (или численно подавленному) врагу."""
    assignments: dict[str, tuple[str, list[Vec2], Vec2, bool]] = {}
    if len(ordered_mice) < 2 or not enemies:
        return assignments

    used_mice: set[str] = set()
    used_stops: set[Vec2] = set()

    # Сортируем врагов: приоритет — изолированным, раненым, без брони и с монетами
    sorted_enemies = sorted(
        enemies,
        key=lambda e: (
            int((e.get("equipment") or {}).get("armor", 0) or 0) > 0,
            int(e.get("hp", 100)),
            -int((e.get("pocket") or {}).get("coins", 0)),
        ),
    )

    for en in sorted_enemies:
        if int(en.get("immunityTurns") or 0) > 0:
            continue
        ep = _pt(en.get("position"))
        eid = str(en.get("id", ""))
        if ep is None or not eid:
            continue

        nearby_allies_of_enemy = sum(
            1
            for other in enemies
            if str(other.get("id", "")) != eid
            and _pt(other.get("position")) is not None
            and manhattan(ep, _pt(other.get("position")) or ep) <= 12
        )

        seen_by = {str(sid) for sid in (en.get("seenBy") or ())}
        en_hp = int(en.get("hp", 100))
        eq_en = en.get("equipment") or {}
        has_armor = isinstance(eq_en, dict) and int(eq_en.get("armor", 0) or 0) > 0

        candidates: list[tuple[int, int, str, list[Vec2], Vec2, bool]] = []
        local_stops: set[Vec2] = set()

        for m in ordered_mice:
            mid = str(m.get("id", ""))
            if not mid or mid in used_mice:
                continue
            if seen_by and mid not in seen_by:
                continue
            pos = _pt(m.get("position"))
            if pos is None:
                continue
            hp = int(m.get("hp", 100))
            coins, cheese = _pocket_counts(m)
            coin_cap, _ = _mouse_caps(m)
            if hp <= 75 and cheese > 0:
                continue
            if hp < 50:
                continue
            if coins >= coin_cap and manhattan(pos, memory.exit_pos) <= 45:
                continue
            dash_cd = int(m.get("dashCooldown") or m.get("attackCooldown") or 0)
            if dash_cd > 0:
                continue
            facing_vec = DIRS.get(str(m.get("facing", "")).lower())
            if facing_vec is None:
                continue

            stop_cell = (ep[0] - facing_vec[0], ep[1] - facing_vec[1])
            if (
                stop_cell in memory.walls
                or stop_cell in hard_avoid
                or stop_cell in used_stops
                or stop_cell in local_stops
                or stop_cell in enemy_positions
            ):
                continue

            speed = max(1, int(m.get("speed", 5)))
            base_range = 8 + (speed - 5)
            max_range = base_range + (3 if (cheese >= 1 and hp >= 85) else 0)
            if manhattan(pos, stop_cell) > max_range:
                continue

            if pos == stop_cell:
                full = [ep]
            else:
                to_stop = bfs_known_path(
                    pos,
                    stop_cell,
                    memory.walls,
                    hard_avoid | enemy_positions,
                    memory.cells,
                    max_expansions=400,
                )
                full = [*to_stop, ep] if (to_stop and to_stop[-1] == stop_cell) else []

            if not full or len(full) - 1 > max_range:
                continue
            use_boost = (len(full) - 1) > base_range
            dmg = _raw_dash_damage(en, stop_cell)
            role = role_profiles.get(mid, ("CARRIER", {}))[0]
            priority_bonus = 1 if ("GUARD" in role or coins == 0) else 0
            # Сортируем по урону, затем по приоритету (свободные бойцы первыми), затем по краткости пути
            candidates.append((dmg, priority_bonus, mid, full, stop_cell, use_boost))
            local_stops.add(stop_cell)

        # Требуем численное превосходство над одиночкой (или >=2x над мелкой группой)
        if len(candidates) < max(2, 2 * (nearby_allies_of_enemy + 1)):
            continue

        candidates.sort(key=lambda x: (x[0], x[1], -len(x[3])), reverse=True)

        # Набираем минимально достаточную пачку для килла (при armor 1-й слабый удар снимает броню)
        selected: list[tuple[int, int, str, list[Vec2], Vec2, bool]] = []
        raw_sum = 0
        min_dmg = 999
        for cand in candidates:
            selected.append(cand)
            raw_sum += cand[0]
            min_dmg = min(min_dmg, cand[0])
            effective_dmg = (raw_sum - min_dmg) if has_armor else raw_sum
            if effective_dmg >= en_hp and len(selected) >= 2:
                break

        effective_dmg = (raw_sum - min_dmg) if has_armor else raw_sum
        strong_gang = nearby_allies_of_enemy == 0 and len(selected) >= 3 and not has_armor
        if effective_dmg < en_hp and not strong_gang:
            continue

        for _, _, mid, full, stop_cell, use_boost in selected:
            assignments[mid] = (eid, full, stop_cell, use_boost)
            used_mice.add(mid)
            used_stops.add(stop_cell)

    return assignments


def plan_moves_with_paths(
    state: dict[str, Any], memory: MapMemory | None = None
) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
    """Рассчитывает команды на ход для отряда мышей DatsEscape."""
    if memory is None:
        memory = MapMemory()
    memory.update(state)

    mice = state.get("mice") or []
    enemies = state.get("enemy") or []
    turn_no = int(state.get("turnNo") or 0)

    hard_balls, soft_balls = _ball_danger_zones(state, memory)
    # ВСЕ обнаруженные ямы (known_pits) постоянно запрещены на весь раунд — не ходим по ним даже после КД!
    active_pits = set(memory.known_pits.keys())
    active_teleports = {
        p for p, trig in memory.known_teleports.items() if turn_no >= trig + 5
    }
    inactive_traps = {
        p for p, trig in memory.known_teleports.items() if turn_no < trig + 5
    }
    hard_avoid = active_pits | active_teleports | hard_balls
    any_healthy_explorer = any(
        int(m.get("hp", 100)) > 60
        or int(((m.get("equipment") or {}) if isinstance(m.get("equipment"), dict) else {}).get("cap", 0) or 0) > 0
        for m in mice
    )

    # Враги по каждой видящей мыши + расширенные зоны угрозы боеспособных врагов (дальность рывка 8+)
    enemies_by_mouse: dict[str, list[dict[str, Any]]] = {}
    enemy_threat_cells: set[Vec2] = set()
    enemy_close_danger: set[Vec2] = set()
    enemy_positions: set[Vec2] = set()
    ready_enemy_positions: list[Vec2] = []
    for en in enemies:
        ep = _pt(en.get("position"))
        if ep is None:
            continue
        enemy_positions.add(ep)
        for sid in en.get("seenBy") or ():
            enemies_by_mouse.setdefault(str(sid), []).append(en)
        if int(en.get("dashCooldown") or 0) <= 1:
            ready_enemy_positions.append(ep)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    if abs(dx) + abs(dy) <= 3:
                        pt = (ep[0] + dx, ep[1] + dy)
                        if pt not in memory.walls:
                            enemy_close_danger.add(pt)
            ef = DIRS.get(str(en.get("facing", "")).lower())
            if ef is not None:
                for step in range(1, 9):
                    c = (ep[0] + ef[0] * step, ep[1] + ef[1] * step)
                    if c in memory.walls:
                        break
                    enemy_threat_cells.add(c)

    claimed_targets: set[Vec2] = set()
    reserved_ends: set[Vec2] = set()
    stationary_cells: set[Vec2] = set()
    all_positions: dict[str, Vec2] = {}
    for m in mice:
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if mid and pos is not None:
            all_positions[mid] = pos

    def _free_neighbors(pos: Vec2) -> int:
        taken = memory.walls | hard_avoid | set(all_positions.values()) | enemy_positions
        return sum(1 for dx, dy in ORTHO_STEPS if (pos[0] + dx, pos[1] + dy) not in taken)

    # Приоритет: 1) монеты в кармане (эвакуация), 2) больше свободных соседей (передние выходят первыми)
    ordered = sorted(
        mice,
        key=lambda m: (
            _pocket_counts(m)[0],
            _free_neighbors(_pt(m.get("position")) or (0, 0)),
        ),
        reverse=True,
    )

    commands: list[dict[str, Any]] = []
    bot_paths: dict[str, list[list[int]]] = {}
    recall_squad = False
    memory.mouse_roles = {}
    role_profiles = _compute_role_profiles(ordered, memory, turn_no)
    gang_dashes = (
        _plan_gang_dashes(
            ordered,
            enemies,
            memory,
            hard_avoid,
            enemy_positions,
            role_profiles,
        )
        if memory.exit_route_ready
        else {}
    )

    for idx_m, m in enumerate(ordered):
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if not mid or pos is None:
            continue
        role, r_weights = role_profiles.get(mid, ("SCOUT", {"explore": 0.8, "loot": 0.5, "evac": 0.2, "guard": 0.2}))
        memory.mouse_roles[mid] = role

        # Детектор застревания: короткий пинг-понг И широкие маятниковые циклы в карманах без прогресса к выходу
        trail = memory.recent_trail.setdefault(mid, deque(maxlen=24))
        trail.append(pos)
        cur_exit_d = manhattan(pos, memory.exit_pos)
        prev_best_d = memory.best_dist_seen.get(mid)
        if prev_best_d is None or cur_exit_d < prev_best_d:
            memory.best_dist_seen[mid] = cur_exit_d
            memory.no_progress_turns[mid] = 0
        else:
            memory.no_progress_turns[mid] = memory.no_progress_turns.get(mid, 0) + 1

        tail_list = list(trail)
        short_pingpong = len(tail_list) >= 8 and len(set(tail_list[-12:])) <= 4
        revisited_loop = (
            len(tail_list) >= 10
            and memory.no_progress_turns.get(mid, 0) >= 5
            and any(manhattan(pos, old_p) <= 1 for old_p in tail_list[-16:-3])
        )
        small_bbox = False
        if len(tail_list) >= 16 and memory.no_progress_turns.get(mid, 0) >= 8:
            xs = [p[0] for p in tail_list[-16:]]
            ys = [p[1] for p in tail_list[-16:]]
            small_bbox = (max(xs) - min(xs)) + (max(ys) - min(ys)) <= 32
        is_oscillating = short_pingpong or revisited_loop or small_bbox

        if memory.last_pos.get(mid) == pos or is_oscillating:
            memory.stuck_turns[mid] = memory.stuck_turns.get(mid, 0) + 1
            if memory.stuck_turns[mid] >= 2 or is_oscillating:
                prev_goal = memory.last_goal.get(mid)
                if prev_goal is not None:
                    memory.failed_targets.setdefault(mid, {})[prev_goal] = turn_no + 15
                if revisited_loop or small_bbox:
                    memory.no_progress_turns[mid] = 0
        else:
            memory.stuck_turns[mid] = 0
        memory.last_pos[mid] = pos
        recent_set = set(trail) - {pos}
        mouse_failed = {c for c, exp in memory.failed_targets.get(mid, {}).items() if exp > turn_no}

        hp = int(m.get("hp", 100))
        speed = max(1, int(m.get("speed", 5)))
        coins, cheese = _pocket_counts(m)
        coin_cap, cheese_cap = _mouse_caps(m)
        eq_map = m.get("equipment") if isinstance(m.get("equipment"), dict) else {}
        dash_cd = int(m.get("dashCooldown") or m.get("attackCooldown") or 0)

        # 1. Лечение: 75 HP сносит 1 шар, поэтому лечимся при hp <= 75 заранее
        if hp <= 75 and cheese > 0:
            heal_amt = 2 if (hp <= 25 and cheese >= 2 and (coins >= 1 or bool(enemies_by_mouse.get(mid)))) else 1
            commands.append({"id": mid, "heal": heal_amt})
            reserved_ends.add(pos)
            stationary_cells.add(pos)
            continue

        dist_to_exit = manhattan(pos, memory.exit_pos)
        has_cap = int(eq_map.get("cap", 0) or 0) > 0
        is_fragile = hp <= 60 and not has_cap
        has_gear = any(int(eq_map.get(k, 0) or 0) > 0 for k in ("boots", "cap", "armor", "belt"))
        # В Фазе 1: если отряд выбит до 1 последней мыши далеко от выхода — сразу recall (спавним полный отряд 10 мышей!)
        # Также отзываем пустую смертельно раненую последнюю мышь далеко от выхода.
        should_recall_last = (
            len(mice) == 1
            and not memory.exit_route_ready
            and dist_to_exit > 35
            and (
                memory.gen_peak_mice >= 2
                or (hp <= 50 and not has_cap and cheese == 0 and coins == 0 and not has_gear and dist_to_exit > 80)
            )
        )
        if should_recall_last:
            # Передаём recall=True в корне запроса (фаза 6), при этом сохраняем fallback path в mice[],
            # чтобы сервер не отклонил запрос с 'empty command: no mouse paths provided'
            memory.recalled_ids.add(mid)
            recall_squad = True

        # Формируем матрицу мягких штрафов для A*
        penalties: dict[Vec2, float] = {}
        ball_lane_pen = 48.0 if (hp <= 75 and cheese == 0) else 18.0
        for c in memory.ball_lanes:
            penalties[c] = penalties.get(c, 0.0) + ball_lane_pen
        for c in soft_balls:
            penalties[c] = penalties.get(c, 0.0) + (48.0 if hp <= 75 else 18.0)
        for c in inactive_traps:
            penalties[c] = penalties.get(c, 0.0) + 6.0
        for c in recent_set:
            penalties[c] = penalties.get(c, 0.0) + 0.65
        if is_fragile and cheese == 0:
            # Мышь на <= 60 HP без каски и сыра избегает непроверенных клеток: яма снесёт 50 HP и оставит под удар!
            fragile_pen = 40.0 if any_healthy_explorer else 18.0
            for c in memory.cells:
                if c not in memory.verified_safe and c not in memory.highway_cells:
                    penalties[c] = penalties.get(c, 0.0) + fragile_pen
        # Любая мышь (даже 100 HP в Фазе 1) избегает попадания под рывок и в упор к боеспособным врагам!
        e_pen = 40.0 if is_fragile else 18.0
        for c in enemy_threat_cells:
            penalties[c] = penalties.get(c, 0.0) + e_pen
        for c in enemy_close_danger:
            penalties[c] = penalties.get(c, 0.0) + (e_pen * 1.5)
        if is_fragile and ready_enemy_positions:
            for ep in ready_enemy_positions:
                if manhattan(pos, ep) <= 12:
                    for dx in range(-8, 9):
                        rem = 8 - abs(dx)
                        for dy in range(-rem, rem + 1):
                            c = (ep[0] + dx, ep[1] + dy)
                            if c in memory.cells and c not in memory.walls:
                                d_e = abs(dx) + abs(dy)
                                penalties[c] = penalties.get(c, 0.0) + max(4.0, (9 - d_e) * 4.5)

        # Союзники могут проходить друг сквозь друга по пути, запрещаем только клетки уже стоящих на месте мышей
        base_avoid_without_tp = active_pits | hard_balls | stationary_cells
        mouse_hard_avoid = base_avoid_without_tp | active_teleports

        # 2a. Скоординированный ганг толпой по одинокому врагу (приоритетнее индивидуального бега)
        gang_order = gang_dashes.get(mid)
        if gang_order is not None:
            eid, full, stop_cell, use_boost = gang_order
            if stop_cell not in reserved_ends and stop_cell not in stationary_cells:
                dash_cmd: dict[str, Any] = {"id": mid, "target": eid, "path": [list(p) for p in full]}
                if use_boost:
                    dash_cmd["boost"] = True
                commands.append(dash_cmd)
                reserved_ends.add(stop_cell)
                all_positions.pop(mid, None)
                memory.last_sent_paths[mid] = full
                bot_paths[mid] = [list(pos), *[list(p) for p in full]]
                continue

        # 2b. Атакующий рывок: в Фазе 1 только если враг стоит прямо по пути (<= 4 кл) и свободный килл; в Фазе 2 — полноценный бой
        vis_enemies = [
            e
            for e in enemies_by_mouse.get(mid, [])
            if int(e.get("immunityTurns") or 0) <= 0
        ]
        facing_vec = DIRS.get(str(m.get("facing", "")).lower())
        if dash_cd <= 0 and vis_enemies and facing_vec is not None:
            dash_range = 8 + (speed - 5)
            did_dash = False
            for en in sorted(vis_enemies, key=lambda e: manhattan(pos, _pt(e.get("position")) or pos)):
                ep = _pt(en.get("position"))
                eid = str(en.get("id", ""))
                if ep is None or not eid:
                    continue
                if not memory.exit_route_ready and manhattan(pos, ep) > 4:
                    continue
                stop_cell = (ep[0] - facing_vec[0], ep[1] - facing_vec[1])
                if (
                    stop_cell in memory.walls
                    or stop_cell in mouse_hard_avoid
                    or stop_cell in reserved_ends
                    or stop_cell in enemy_positions
                    or manhattan(pos, stop_cell) > dash_range
                ):
                    continue
                exp_dmg = _expected_dash_damage(pos, en, stop_cell)
                en_hp = int(en.get("hp", 100))
                en_coins = int((en.get("pocket") or {}).get("coins", 0))
                # Проверяем, выгодно ли атаковать с учётом роли мыши
                is_free_kill = exp_dmg >= en_hp and hp >= 50
                is_rich_target = en_coins >= 1 and coins < 2 and hp >= 75
                is_guardian_brawl = (role == "GUARDIAN") and coins == 0 and hp >= 80 and exp_dmg >= 20
                is_safe_brawl = (
                    (role != "PATHFINDER" or manhattan(pos, ep) <= 4)
                    and coins == 0
                    and hp >= 85
                    and exp_dmg >= 20
                )
                if not (is_free_kill or is_rich_target or is_guardian_brawl or is_safe_brawl):
                    continue
                if pos == stop_cell:
                    full = [ep]
                else:
                    to_stop = bfs_known_path(
                        pos,
                        stop_cell,
                        memory.walls,
                        mouse_hard_avoid | enemy_positions,
                        memory.cells,
                        penalties=penalties,
                        max_expansions=450,
                    )
                    full = [*to_stop, ep] if (to_stop and to_stop[-1] == stop_cell) else []
                if full and len(full) <= dash_range + 1:
                    commands.append({"id": mid, "target": eid, "path": [list(p) for p in full]})
                    reserved_ends.add(stop_cell)
                    memory.last_sent_paths[mid] = full
                    bot_paths[mid] = [list(pos), *[list(p) for p in full]]
                    did_dash = True
                    break
            if did_dash:
                continue

        # 3. Выбор цели по фазам:
        #    Фаза 1 (путь к выходу НЕ найден) -> только разведка пути + сыр/каска/сапоги на выживание
        #    Фаза 2 (exit_route_ready)        -> командный фарм и конвой по проверенной магистрали
        is_near_exit = dist_to_exit <= 55
        if not memory.exit_route_ready:
            must_evacuate = coins >= 1 and turn_no >= 820
        else:
            must_evacuate = (
                coins >= coin_cap
                or (coins >= 2 and is_near_exit)
                or (coins >= 1 and turn_no >= 790)
                or (coins >= 1 and hp <= 45 and dist_to_exit <= 95)
            )
        # Если отряд почти выбит (<=2 мышей) далеко от центра и дойти с грузом нереально -> добираем лут ближе к трассе (Death-Drop)
        death_drop_mode = (
            memory.exit_route_ready
            and len(mice) <= 2
            and dist_to_exit > 85
            and hp <= 50
            and cheese == 0
            and (coins >= 1 or has_gear)
            and coins < coin_cap
        )

        # Плавный радиус отклонения за лутом
        if not memory.exit_route_ready:
            max_loot_dist = 0
        elif must_evacuate and coins >= coin_cap:
            max_loot_dist = 0
        elif death_drop_mode:
            max_loot_dist = 16
        elif must_evacuate:
            max_loot_dist = 4 if coins >= 2 else 7
        else:
            fill_ratio = coins / max(1, coin_cap)
            base_dev = 3.0 if "PATH" in role and fill_ratio < 0.2 else (4.0 + r_weights["loot"] * 14.0 * (1.0 - fill_ratio * 0.55))
            max_loot_dist = int(round(max(2.0, min(22.0, base_dev))))

        full_path: list[Vec2] = []
        if is_oscillating or memory.stuck_turns.get(mid, 0) >= 3:
            memory.locked_goal.pop(mid, None)
            full_path = _choose_inward_path(
                pos,
                mid,
                memory,
                mouse_hard_avoid,
                penalties,
                claimed_targets,
                mouse_failed | recent_set,
                turn_no=turn_no,
                force_frontier=True,
            )
            # Аварийный прыжок через телепорт, если мышь застряла в закрытом кольце без другого прохода
            if not full_path and active_teleports:
                nearest_tp = min(active_teleports, key=lambda tp: manhattan(pos, tp))
                full_path = bfs_known_path(
                    pos,
                    nearest_tp,
                    memory.walls,
                    base_avoid_without_tp,
                    memory.cells,
                    penalties=penalties,
                )
                if not full_path and manhattan(pos, nearest_tp) == 1 and nearest_tp not in memory.walls:
                    full_path = [nearest_tp]
            if full_path:
                memory.last_goal[mid] = full_path[-1]
        elif must_evacuate:
            # На эвакуации: поддерживаем резерв сыра (cheese == 0) или срочно добираем при hp <= 75, плюс попутный лут
            opportunistic_goal: Vec2 | None = None
            if cheese == 0:
                best_ch_d = 8 if hp <= 75 else 6
                for ch_pos in memory.cheese:
                    if ch_pos in claimed_targets or ch_pos in mouse_hard_avoid or ch_pos in mouse_failed:
                        continue
                    d = manhattan(pos, ch_pos)
                    if d < best_ch_d and (hp <= 75 or manhattan(ch_pos, memory.exit_pos) <= dist_to_exit + 4):
                        best_ch_d = d
                        opportunistic_goal = ch_pos
            if opportunistic_goal is None and coins < coin_cap:
                for eq_pos, (eq_type, raw_eq) in memory.equipment.items():
                    if eq_pos in claimed_targets or eq_pos in mouse_hard_avoid or eq_pos in mouse_failed:
                        continue
                    if manhattan(pos, eq_pos) <= max(2, max_loot_dist):
                        if eq_type == "bags" and _bag_value(raw_eq, eq_map, cheese < cheese_cap) > 0 and int(raw_eq.get("coins", 0) or 0) > 0:
                            opportunistic_goal = eq_pos
                            break
                        if eq_type == "boots" and int(eq_map.get("boots", 0) or 0) <= 0:
                            opportunistic_goal = eq_pos
                            break
            if opportunistic_goal is None and coins < coin_cap and max_loot_dist > 0:
                best_c: tuple[int, Vec2] | None = None
                for c_pos in memory.coins:
                    if c_pos in claimed_targets or c_pos in mouse_hard_avoid or c_pos in mouse_failed:
                        continue
                    dc = manhattan(pos, c_pos)
                    if dc <= max(speed, max_loot_dist) and manhattan(c_pos, memory.exit_pos) <= dist_to_exit + max_loot_dist:
                        if best_c is None or dc < best_c[0]:
                            best_c = (dc, c_pos)
                if best_c is not None:
                    opportunistic_goal = best_c[1]
            if opportunistic_goal is not None:
                claimed_targets.add(opportunistic_goal)
                memory.last_goal[mid] = opportunistic_goal
                full_path = bfs_known_path(
                    pos, opportunistic_goal, memory.walls, mouse_hard_avoid, memory.cells, penalties=penalties
                )
            else:
                full_path = _choose_inward_path(
                    pos, mid, memory, mouse_hard_avoid, penalties, claimed_targets, mouse_failed, turn_no=turn_no
                )
                if full_path:
                    memory.last_goal[mid] = full_path[-1]
        else:
            candidates: list[tuple[float, Vec2]] = []
            need_cheese = cheese < cheese_cap

            for eq_pos, (eq_type, raw_eq) in memory.equipment.items():
                if eq_pos in claimed_targets or eq_pos in mouse_hard_avoid or eq_pos in mouse_failed:
                    continue
                d = manhattan(pos, eq_pos)
                if not memory.exit_route_ready:
                    # В Фазе 1 никаких отклонений за экипом/монетами: разрешаем только мешок прямо на шаг в сторону (<= 4) с boots/cap
                    if eq_type != "bags" or d > 4:
                        continue
                    has_survival_gear = any(int(raw_eq.get(k, 0) or 0) > 0 and int(eq_map.get(k, 0) or 0) <= 0 for k in ("boots", "cap"))
                    if not has_survival_gear:
                        continue
                elif d > max_loot_dist and not death_drop_mode:
                    continue
                if eq_type == "bags":
                    val = _bag_value(raw_eq, eq_map, need_cheese, role=role)
                    if val <= 0:
                        continue
                else:
                    sing = EQ_SINGULAR.get(eq_type)
                    if sing and int(eq_map.get(sing, 0) or 0) > 0:
                        continue
                    val = _equipment_role_score(eq_type, role)
                val *= 0.8 + 0.6 * r_weights["loot"]
                candidates.append((val / (d + 1.0), eq_pos))

            if memory.exit_route_ready and coins < coin_cap:
                for c_pos, amt in memory.coins.items():
                    if c_pos in claimed_targets or c_pos in mouse_hard_avoid or c_pos in mouse_failed:
                        continue
                    d = manhattan(pos, c_pos)
                    if d > max_loot_dist:
                        continue
                    coin_mult = 24.0 + 14.0 * r_weights["loot"]
                    candidates.append(((coin_mult * amt) / (d + 1.0), c_pos))

            if need_cheese and (memory.exit_route_ready or cheese == 0 or (hp <= 75 and cheese < 2)):
                if is_fragile and cheese == 0:
                    cheese_search_limit = 16
                elif not memory.exit_route_ready:
                    cheese_search_limit = 8 if cheese == 0 else 5
                else:
                    cheese_search_limit = max(max_loot_dist, 9 if cheese == 0 else max_loot_dist)
                for ch_pos, amt in memory.cheese.items():
                    if ch_pos in claimed_targets or ch_pos in mouse_hard_avoid or ch_pos in mouse_failed:
                        continue
                    d = manhattan(pos, ch_pos)
                    if d > cheese_search_limit:
                        continue
                    if is_fragile and cheese == 0:
                        cheese_weight = 65.0
                    elif hp <= 75 and cheese == 0:
                        cheese_weight = 48.0
                    elif cheese == 0:
                        cheese_weight = 32.0
                    else:
                        cheese_weight = 6.0
                    candidates.append(((cheese_weight * amt) / (d + 1.0), ch_pos))

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                chosen_goal = candidates[0][1]
                claimed_targets.add(chosen_goal)
                memory.last_goal[mid] = chosen_goal
                full_path = bfs_known_path(
                    pos, chosen_goal, memory.walls, mouse_hard_avoid, memory.cells, penalties=penalties
                )
            else:
                full_path = _choose_inward_path(
                    pos,
                    mid,
                    memory,
                    mouse_hard_avoid,
                    penalties,
                    claimed_targets,
                    mouse_failed,
                    turn_no=turn_no,
                    force_frontier=("SCOUT" in role and turn_no % 6 == 0),
                )
                if full_path:
                    memory.last_goal[mid] = full_path[-1]

        step_path = full_path[:speed]

        # Останавливаемся ровно на клетке эвакуации 5x5, чтобы не проскочить её сквозь
        stopped_on_exit = False
        if memory.exit_cells and (must_evacuate or coins > 0):
            for idx_step, cell in enumerate(step_path):
                if cell in memory.exit_cells:
                    step_path = step_path[: idx_step + 1]
                    stopped_on_exit = True
                    break

        other_waiting = {p for oid, p in all_positions.items() if oid != mid}
        blocked_stops = reserved_ends | other_waiting | stationary_cells | enemy_positions | hard_balls

        # Гарантируем подбор полезного лута вдоль маршрута (остановка на клетке лута)
        if not stopped_on_exit:
            step_path = _trim_path_for_loot(
                step_path,
                coins=coins,
                cheese=cheese,
                coin_cap=coin_cap,
                cheese_cap=cheese_cap,
                eq_map=eq_map,
                memory=memory,
                blocked_cells=blocked_stops,
            )

        # Запрещаем конечную клетку, занятую другой походившей или ждущей мышью (убираем коллизии)
        while step_path and step_path[-1] in blocked_stops:
            step_path.pop()

        # Если путь в узком коридоре обнулился из-за встречных союзников или на тупике — пробуем шаг в свободную соседнюю клетку
        if not step_path:
            aside_candidates = []
            for dx, dy in ORTHO_STEPS:
                nb = (pos[0] + dx, pos[1] + dy)
                if nb in memory.walls or nb in mouse_hard_avoid or nb in blocked_stops:
                    continue
                aside_candidates.append((0 if nb in memory.verified_safe else 1, manhattan(nb, memory.exit_pos), nb))
            if aside_candidates:
                aside_candidates.sort(key=lambda x: (x[0], x[1]))
                step_path = [aside_candidates[0][2]]

        if step_path:
            reserved_ends.add(step_path[-1])
            all_positions.pop(mid, None)
            memory.last_sent_paths[mid] = step_path
            commands.append({"id": mid, "path": [list(p) for p in step_path]})
            bot_paths[mid] = [list(pos), *[list(p) for p in step_path]]
        else:
            reserved_ends.add(pos)
            stationary_cells.add(pos)
            # Поворот без path отправляем только если в этом же запросе есть хотя бы одна команда с path
            if any("path" in c for c in commands):
                best_dir: Vec2 | None = None
                for dx, dy in ORTHO_STEPS:
                    nxt = (pos[0] + dx, pos[1] + dy)
                    if nxt not in memory.cells and nxt not in memory.walls:
                        best_dir = (dx, dy)
                        break
                if best_dir is None:
                    best_dir = (memory.exit_pos[0] - pos[0], memory.exit_pos[1] - pos[1])
                if best_dir != (0, 0):
                    commands.append({"id": mid, "facing": _dir_name(best_dir[0], best_dir[1])})

    payload: dict[str, Any] = {
        "roundId": state.get("roundId", ""),
        "turnNo": turn_no,
        "mice": commands,
    }
    if recall_squad:
        payload["recall"] = True
    return payload, bot_paths


def plan_moves(state: dict[str, Any], memory: MapMemory | None = None) -> dict[str, Any]:
    """Возвращает payload команды для POST /api/move DatsEscape."""
    payload, _ = plan_moves_with_paths(state, memory)
    return payload
