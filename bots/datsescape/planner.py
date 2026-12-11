"""Планировщик ходов для DatsEscape: память карты, BFS-маршруты, эвакуация, рывки и сбор лута."""

from __future__ import annotations

from collections import deque
from typing import Any

Vec2 = tuple[int, int]

DIRS: dict[str, Vec2] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
ORTHO_STEPS: tuple[Vec2, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def manhattan(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _pt(raw: Any) -> Vec2 | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


class MapMemory:
    """Память исследованной карты в пределах одного раунда."""

    def __init__(self) -> None:
        self.round_id: str = ""
        self.cells: set[Vec2] = set()
        self.walls: set[Vec2] = set()
        self.known_traps: set[Vec2] = set()
        self.coins: dict[Vec2, int] = {}
        self.cheese: dict[Vec2, int] = {}
        self.equipment: dict[Vec2, str] = {}
        self.exit_pos: Vec2 = (0, 0)

    def update(self, state: dict[str, Any]) -> None:
        rid = str(state.get("roundId", ""))
        if rid and rid != self.round_id:
            self.round_id = rid
            self.cells.clear()
            self.walls.clear()
            self.known_traps.clear()
            self.coins.clear()
            self.cheese.clear()
            self.equipment.clear()
            self.exit_pos = (0, 0)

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

        # Очищаем устаревший лут в текущей видимой области перед обновлением
        for c in visible_cells:
            self.coins.pop(c, None)
            self.cheese.pop(c, None)
            self.equipment.pop(c, None)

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
                p = _pt(raw)
                if p is not None:
                    self.equipment[p] = eq_key

        for ev in state.get("trapEvents") or ():
            p = _pt(ev.get("position") if isinstance(ev, dict) else ev)
            if p is not None:
                self.known_traps.add(p)

        # Выход в центре: если (0, 0) не в стенах, ориентируемся на (0, 0), иначе центр масс карты
        if (0, 0) in self.walls and self.cells:
            xs = [c[0] for c in self.cells]
            ys = [c[1] for c in self.cells]
            self.exit_pos = ((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2)


def bfs_next_path(
    start: Vec2,
    goal: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    max_expansions: int = 8000,
) -> list[Vec2]:
    """Ищет кратчайший ортогональный путь от start к goal (или ближайшей к goal клетке)."""
    if start == goal:
        return []
    q: deque[Vec2] = deque([start])
    parent: dict[Vec2, Vec2 | None] = {start: None}
    best_node = start
    best_dist = manhattan(start, goal)
    expansions = 0

    while q and expansions < max_expansions:
        cur = q.popleft()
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
            if nxt in parent or nxt in walls or nxt in avoid:
                continue
            # Если известна карта, разрешаем идти по известным клеткам и по границе разведки
            if known_cells and nxt not in known_cells and cur not in known_cells:
                continue
            parent[nxt] = cur
            q.append(nxt)

    if best_node == start:
        return []
    path: list[Vec2] = []
    cur: Vec2 | None = best_node
    while cur is not None and cur != start:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


def bfs_explore_path(
    start: Vec2,
    walls: set[Vec2],
    avoid: set[Vec2],
    known_cells: set[Vec2],
    exit_pos: Vec2,
    claimed_targets: set[Vec2],
    max_expansions: int = 8000,
) -> list[Vec2]:
    """Одним BFS находит достижимую границу тумана войны с приоритетом движения к exit_pos."""
    q: deque[tuple[Vec2, int]] = deque([(start, 0)])
    parent: dict[Vec2, Vec2 | None] = {start: None}
    candidates: list[tuple[float, Vec2]] = []
    expansions = 0

    while q and expansions < max_expansions:
        cur, dist = q.popleft()
        expansions += 1
        for dx, dy in ORTHO_STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in parent or nxt in walls or nxt in avoid:
                continue
            if nxt not in known_cells:
                if nxt not in claimed_targets:
                    score = (dist + 1) + manhattan(nxt, exit_pos) * 1.25
                    candidates.append((score, nxt))
                parent[nxt] = cur
                continue
            parent[nxt] = cur
            q.append((nxt, dist + 1))

    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    target = candidates[0][1]
    claimed_targets.add(target)
    path: list[Vec2] = []
    cur: Vec2 | None = target
    while cur is not None and cur != start:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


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


def _danger_ball_cells(state: dict[str, Any]) -> set[Vec2]:
    danger: set[Vec2] = set()
    for t in state.get("traps") or ():
        if isinstance(t, dict):
            pos = _pt(t.get("position") or t.get("pos"))
            if pos is not None:
                danger.add(pos)
                d = _pt(t.get("direction") or t.get("dir"))
                if d is not None:
                    for step in range(1, 5):
                        danger.add((pos[0] + d[0] * step, pos[1] + d[1] * step))
        else:
            p = _pt(t)
            if p is not None:
                danger.add(p)
    return danger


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
    danger_balls = _danger_ball_cells(state)
    avoid = memory.known_traps | danger_balls

    # Группируем врагов, видимых каждой мышью
    enemies_by_mouse: dict[str, list[dict[str, Any]]] = {}
    for en in enemies:
        ep = _pt(en.get("position"))
        if ep is None:
            continue
        for sid in en.get("seenBy") or ():
            enemies_by_mouse.setdefault(str(sid), []).append(en)

    claimed_targets: set[Vec2] = set()
    reserved_ends: set[Vec2] = set()
    current_positions: dict[str, Vec2] = {}
    for m in mice:
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if mid and pos is not None:
            current_positions[mid] = pos
    enemy_positions: set[Vec2] = {
        ep for en in enemies if (ep := _pt(en.get("position"))) is not None
    }
    commands: list[dict[str, Any]] = []
    bot_paths: dict[str, list[list[int]]] = {}

    def _free_neighbors(pos: Vec2) -> int:
        taken = memory.walls | avoid | set(current_positions.values()) | enemy_positions
        return sum(1 for dx, dy in ORTHO_STEPS if (pos[0] + dx, pos[1] + dy) not in taken)

    # Сортируем мышей: сначала с монетами, затем тех, у кого больше свободных соседей (передние выходят первыми)
    ordered = sorted(
        mice,
        key=lambda m: (
            _pocket_counts(m)[0],
            _free_neighbors(_pt(m.get("position")) or (0, 0)),
        ),
        reverse=True,
    )

    for m in ordered:
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if not mid or pos is None:
            continue

        other_occupied = {p for oid, p in current_positions.items() if oid != mid}
        mouse_avoid = avoid | reserved_ends | other_occupied | enemy_positions

        hp = int(m.get("hp", 100))
        speed = max(1, int(m.get("speed", 5)))
        coins, cheese = _pocket_counts(m)
        coin_cap, _ = _mouse_caps(m)
        dash_cd = int(m.get("dashCooldown") or m.get("attackCooldown") or 0)

        # 1. Лечение при низком HP и наличии сыра
        if hp <= 50 and cheese > 0:
            commands.append({"id": mid, "heal": 1})
            reserved_ends.add(pos)
            current_positions.pop(mid, None)
            continue

        # 2. Атакующий рывок по видимому сопернику
        vis_enemies = enemies_by_mouse.get(mid, [])
        if dash_cd <= 0 and vis_enemies:
            dash_range = 8 + (speed - 5)
            best_enemy = min(
                vis_enemies,
                key=lambda e: manhattan(pos, _pt(e.get("position")) or pos),
            )
            ep = _pt(best_enemy.get("position"))
            eid = str(best_enemy.get("id", ""))
            if ep is not None and eid and manhattan(pos, ep) <= dash_range + 1:
                full = bfs_next_path(
                    pos, ep, memory.walls, avoid | reserved_ends | other_occupied, memory.cells, max_expansions=400
                )
                if full and full[-1] == ep and len(full) - 1 <= dash_range:
                    stop_cell = full[-2] if len(full) >= 2 else pos
                    if stop_cell not in reserved_ends and stop_cell not in other_occupied:
                        commands.append({"id": mid, "target": eid, "path": [list(p) for p in full]})
                        reserved_ends.add(stop_cell)
                        current_positions.pop(mid, None)
                        bot_paths[mid] = [list(pos), *[list(p) for p in full]]
                        continue

        # 3. Выбор цели: эвакуация в центр или сбор лута / исследование
        must_evacuate = (
            coins >= coin_cap
            or (coins > 0 and turn_no >= 850)
            or (coins >= 2 and hp <= 40)
        )
        chosen_goal: Vec2 | None = None

        full_path: list[Vec2] = []
        if must_evacuate:
            chosen_goal = memory.exit_pos
            full_path = bfs_next_path(pos, chosen_goal, memory.walls, mouse_avoid, memory.cells)
        else:
            candidates: list[tuple[float, Vec2]] = []
            for eq_pos, eq_type in memory.equipment.items():
                if eq_pos in claimed_targets or eq_pos in mouse_avoid:
                    continue
                val = 18.0 if eq_type == "bags" else 14.0
                d = manhattan(pos, eq_pos)
                candidates.append((val / (d + 1.0), eq_pos))
            for c_pos, amt in memory.coins.items():
                if c_pos in claimed_targets or c_pos in mouse_avoid:
                    continue
                d = manhattan(pos, c_pos)
                candidates.append(((15.0 * amt) / (d + 1.0), c_pos))
            for ch_pos, amt in memory.cheese.items():
                if ch_pos in claimed_targets or ch_pos in mouse_avoid:
                    continue
                d = manhattan(pos, ch_pos)
                candidates.append(((6.0 * amt) / (d + 1.0), ch_pos))

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                chosen_goal = candidates[0][1]
                claimed_targets.add(chosen_goal)
                full_path = bfs_next_path(pos, chosen_goal, memory.walls, mouse_avoid, memory.cells)
            else:
                full_path = bfs_explore_path(
                    pos,
                    memory.walls,
                    mouse_avoid,
                    memory.cells,
                    memory.exit_pos,
                    claimed_targets,
                )
                if not full_path:
                    full_path = bfs_next_path(pos, memory.exit_pos, memory.walls, mouse_avoid, memory.cells)

        step_path = full_path[:speed]

        # Не заканчиваем путь на клетке, уже занятой другой своей мышью
        while step_path and (step_path[-1] in reserved_ends or step_path[-1] in other_occupied):
            step_path.pop()

        if step_path:
            reserved_ends.add(step_path[-1])
            current_positions.pop(mid, None)
            dx = step_path[-1][0] - (step_path[-2][0] if len(step_path) >= 2 else pos[0])
            dy = step_path[-1][1] - (step_path[-2][1] if len(step_path) >= 2 else pos[1])
            facing = "right" if dx > 0 else "left" if dx < 0 else "down" if dy > 0 else "up"
            commands.append({"id": mid, "path": [list(p) for p in step_path], "facing": facing})
            bot_paths[mid] = [list(pos), *[list(p) for p in step_path]]
        else:
            reserved_ends.add(pos)
            # Если стоим на месте — поворачиваемся к ближайшей неизвестной клетке или к выходу
            best_dir: tuple[int, int] | None = None
            for dx, dy in ORTHO_STEPS:
                nxt = (pos[0] + dx, pos[1] + dy)
                if nxt not in memory.cells and nxt not in memory.walls:
                    best_dir = (dx, dy)
                    break
            if best_dir is not None:
                dx, dy = best_dir
                facing = "right" if dx > 0 else "left" if dx < 0 else "down" if dy > 0 else "up"
                commands.append({"id": mid, "facing": facing})

    payload = {
        "roundId": state.get("roundId", ""),
        "turnNo": turn_no,
        "mice": commands,
    }
    return payload, bot_paths


def plan_moves(state: dict[str, Any], memory: MapMemory | None = None) -> dict[str, Any]:
    """Возвращает payload команды для POST /api/move DatsEscape."""
    payload, _ = plan_moves_with_paths(state, memory)
    return payload


def predict_next_state(state: dict[str, Any], command: dict[str, Any]) -> dict[str, Any]:
    """Прогнозирует состояние на следующий тик."""
    _ = command
    return dict(state)
