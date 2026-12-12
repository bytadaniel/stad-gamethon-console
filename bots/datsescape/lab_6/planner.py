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
from dataclasses import dataclass
import heapq
import math
from typing import Any, Iterable

try:  # пакетный и скриптовый запуск
    from . import balls, column, combat, escape, field, fieldnav, goals, home, hp_policy, rails, traps  # E: combat, F: field
    from . import config as cfg
except ImportError:  # pragma: no cover
    import balls  # type: ignore[no-redef]
    import column  # type: ignore[no-redef]
    import combat  # type: ignore[no-redef]  # E:
    import config as cfg  # type: ignore[no-redef]
    import escape  # type: ignore[no-redef]
    import field  # type: ignore[no-redef]  # F:
    import fieldnav  # type: ignore[no-redef]  # F:
    import goals  # type: ignore[no-redef]
    import home  # type: ignore[no-redef]
    import hp_policy  # type: ignore[no-redef]
    import rails  # type: ignore[no-redef]
    import traps  # type: ignore[no-redef]

Vec2 = tuple[int, int]


@dataclass
class PathCosts:
    """Стоимости шага для A*/BFS. Значения по умолчанию = legacy-поведение."""

    highway: float = 0.58
    safe: float = 0.72
    known: float = 1.0
    fog: float = 1.22
    forbid_fog: bool = False  # True: в туман (неизвестные клетки) не ходить вообще


LEGACY_COSTS = PathCosts()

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


SPAWN_SIDE = 5  # спавн — квадрат 5x5: 86 своих и 49 чужих в логах раундов 16-18, без исключений
JAM_TURNS = 2  # столько ответов collision без шагов подряд — уже не обычная толкотня в колонне


def _dir_name(dx: int, dy: int) -> str:
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "down" if dy >= 0 else "up"


def _same_spawn(cells: Iterable[Vec2]) -> bool:
    """Помещаются ли клетки в один спавн (квадрат SPAWN_SIDE)."""
    xs, ys = zip(*cells)
    return max(xs) - min(xs) < SPAWN_SIDE and max(ys) - min(ys) < SPAWN_SIDE


def _spawn_area(zone: set[Vec2], outside: set[Vec2]) -> set[Vec2]:
    """Клетки, которые входят в спавн наверняка: общая часть всех квадратов 5x5, где есть zone и нет outside."""
    xs, ys = zip(*zone)
    side = range(SPAWN_SIDE)
    boxes = [
        box
        for x in range(max(xs) - SPAWN_SIDE + 1, min(xs) + 1) for y in range(max(ys) - SPAWN_SIDE + 1, min(ys) + 1)
        for box in [{(x + dx, y + dy) for dx in side for dy in side}] if not box & outside
    ]
    return set.intersection(*boxes) if boxes else set(zone)


def _break_jam(
    mice: list[dict[str, Any]], commands: list[dict[str, Any]], bot_paths: dict[str, list[list[int]]],
    memory: MapMemory, hot: set[Vec2],
) -> None:
    """Из мышей с JAM_TURNS ответами collision/0 шагов подряд идёт одна, прочие стоят и смотрят вперёд.

    Скрытая ловушка обрывает пути на одной клетке: при равной длине сервер отменяет оба, и та же команда
    повторялась бы вечно. Одна мышь ловушку откроет. Застряла одна — мешает чужая мышь: уступаем ей ход.
    """
    by_id = {str(m.get("id", "")): m for m in mice}
    stuck = [c for c in commands if memory.jammed.get(c["id"], 0) >= JAM_TURNS and c.get("path") and not c.get("target")]
    cells = {c["id"]: _pt(by_id[c["id"]].get("position")) for c in stuck}

    def fitness(c: dict[str, Any]) -> tuple:
        m, end = by_id[c["id"]], _pt(c["path"][-1])
        return (cells[c["id"]] in hot, end not in cells.values(), int(m.get("hp", 100)), len(c["path"]))

    leader = max(stuck, key=fitness) if len(stuck) > 1 else None
    for c in stuck:
        pos = cells[c["id"]]
        if c is leader or pos in hot or pos in memory.known_traps:  # под шаром и на ловушке не ждут
            continue
        step = c.pop("path")[0]
        c["facing"] = _dir_name(step[0] - pos[0], step[1] - pos[1])
        bot_paths.pop(c["id"], None)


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


def _bag_value(raw: dict[str, Any], eq_map: dict[str, Any], need_cheese: bool) -> float:
    """Оценивает реальную полезность содержимого мешка для конкретной мыши."""
    coins = int(raw.get("coins", 0) or 0)
    cheese = int(raw.get("cheese", 0) or 0)
    score = coins * 30.0
    if need_cheese and cheese > 0:
        score += min(cheese, 2) * 8.0
    for key, val in (("boots", 20.0), ("cap", 18.0), ("armor", 12.0), ("belt", 11.0)):
        if int(raw.get(key, 0) or 0) > 0 and int(eq_map.get(key, 0) or 0) <= 0:
            score += val
    return score


class MapMemory:
    """Единая память карты и состояния отряда в пределах одного раунда."""

    def __init__(self) -> None:
        self.round_id: str = ""
        self.cells: set[Vec2] = set()
        self.walls: set[Vec2] = set()
        self.verified_safe: set[Vec2] = set()
        self.safe_layer_override: set[Vec2] | None = None  # C: подменяет verified_safe в A*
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
        self.spawn_in: set[str] = set()     # мыши, которые ещё не вышли из спавна
        self.spawn_zone: set[Vec2] = set()  # ... и клетки, где они в нём стояли
        self.spawn_out: set[Vec2] = set()   # клетки, где мыши стояли или прошли снаружи
        self.spawn_shut: set[Vec2] = set()  # спавны, закрытые для нас: стоят в walls
        self.jammed: dict[str, int] = {}  # ходов подряд с ответом collision и 0 шагов
        self.recent_trail: dict[str, deque[Vec2]] = {}
        self.last_goal: dict[str, Vec2] = {}
        self.locked_goal: dict[str, tuple[Vec2, int]] = {}
        self.failed_targets: dict[str, dict[Vec2, int]] = {}
        self.last_sent_paths: dict[str, list[Vec2]] = {}
        self.recent_balls: list[tuple[Vec2, Vec2, int]] = []
        self.ball_lanes: set[Vec2] = set()
        self.mouse_orbit_sign: dict[str, int] = {}
        self.prev_allies: dict[str, dict[str, Any]] = {}
        self.generation: int = 1
        self.mouse_roles: dict[str, str] = {}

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

    def _track_spawn(self, state: dict[str, Any], turn_no: int, hits: list[Vec2]) -> None:
        """Спавн для мыши снаружи — стена: сервер в него не пускает (reason "spawn"), а видно его как обычный пол.

        Границ в /api/arena нет, поэтому выводим: спавн — квадрат 5x5 без стен, в нём стояли наши мыши, пока не
        получили иммунитет за выход, или туда не пустило (hits). Чужой спавн обычно ясен по первому же ответу.
        Свой проходим, пока внутри хоть одна мышь; вышли все — закрываем целиком.
        """
        mice = {str(m.get("id", "")): m for m in state.get("mice") or () if m.get("position")}
        at = {mid: _pt(m["position"]) for mid, m in mice.items()}
        if at and not at.keys() & self.prev_allies.keys():  # новый отряд; запущенный посреди раунда бот спавна не видел
            fresh = (bool(self.cells) or turn_no <= 5) and _same_spawn(at.values())
            self.spawn_in = set(at) if fresh else set()
            self.spawn_zone = set()
            if fresh:
                self._open_spawn(set(at.values()))
        for mid, p in at.items():
            if mid in self.spawn_in and not mice[mid].get("immunityTurns") and _same_spawn(self.spawn_zone | {p}):
                self.spawn_zone.add(p)
            else:
                self.spawn_in.discard(mid)
                self.spawn_out.add(p)
        self.spawn_in &= at.keys()
        found = [] if self.spawn_in or not self.spawn_zone else [self.spawn_zone]
        for c in hits:
            if not self.spawn_in or not _same_spawn(self.spawn_zone | {c}):
                found.append({c} | {b for b in self.spawn_shut if _same_spawn((b, c))})
        if not self.spawn_in:
            self.spawn_zone = set()
        for zone in found:
            shut = _spawn_area(zone, self.spawn_out | self.walls - self.spawn_shut) - self.walls
            self.spawn_shut |= shut
            self.walls |= shut
            self.verified_safe -= shut
            self.highway_cells -= shut

    def _open_spawn(self, at: set[Vec2]) -> None:
        """Отряд появился в спавне, который мы закрыли: снова проходим, пока не выйдут."""
        fld = field.get(self)
        dead = fld.dead if fld is not None else set()
        comp = [c for c in at if c in self.spawn_shut]
        seen = set(comp)
        for x, y in comp:  # список растёт; коридор к закрытому спавну поле могло залить как тупик
            for dx, dy in ORTHO_STEPS:
                n = (x + dx, y + dy)
                if n not in seen and (n in self.spawn_shut or n in dead):
                    seen.add(n)
                    comp.append(n)
        self.cells |= seen
        self.walls -= seen
        self.spawn_shut -= seen
        if fld is not None:  # поле сверяет память со своим зеркалом и стены само не снимает
            fld.walls -= seen
            fld.cells -= seen
            fld.dead -= seen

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
            self.spawn_in.clear()
            self.spawn_zone.clear()
            self.spawn_out.clear()
            self.spawn_shut.clear()
            self.recent_trail.clear()
            self.last_goal.clear()
            self.locked_goal.clear()
            self.failed_targets.clear()
            self.last_sent_paths.clear()
            self.recent_balls.clear()
            self.ball_lanes.clear()
            self.mouse_orbit_sign.clear()
            self.prev_allies.clear()
            self.generation = 1
            self.mouse_roles.clear()

        # Фиксируем стены, границы спавнов и ловушки из moves[] предыдущего хода
        cur_mouse_pos_by_id = {
            str(m.get("id", "")): _pt(m.get("position"))
            for m in (state.get("mice") or ())
            if m.get("id") and m.get("position")
        }
        jammed, self.jammed = self.jammed, {}
        spawn_hits: list[Vec2] = []
        for mv in state.get("moves") or ():
            if not isinstance(mv, dict):
                continue
            reason = str(mv.get("reason", ""))
            mid = str(mv.get("mouseId", ""))
            steps = int(mv.get("steps") or 0)
            prev_path = self.last_sent_paths.get(mid) or []
            if mid not in self.spawn_in and reason != "teleport":
                self.spawn_out.update(prev_path[:steps])
            if reason == "collision" and steps == 0:
                self.jammed[mid] = jammed.get(mid, 0) + 1
            if reason in ("wall", "spawn"):
                if 0 <= steps < len(prev_path):
                    blocked = prev_path[steps]
                    if reason == "spawn":
                        spawn_hits.append(blocked)
                        continue
                    self.walls.add(blocked)
                    self.cells.discard(blocked)
                    self.highway_cells.discard(blocked)
            elif reason in ("trap", "teleport"):
                idx = min(max(0, steps - 1), len(prev_path) - 1) if prev_path else -1
                trap_pt = prev_path[idx] if idx >= 0 else _pt(mv.get("position"))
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
                            self.verified_safe.add(safe_pt)
            else:
                for safe_pt in prev_path[:steps]:
                    if safe_pt not in self.known_traps and safe_pt not in self.walls:
                        self.verified_safe.add(safe_pt)
        self._track_spawn(state, turn_no, spawn_hits)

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
        self.cells -= self.spawn_shut  # спавн видно как пол, но войти в него нельзя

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
        for prev_id, prev_info in self.prev_allies.items():
            if prev_id in cur_ally_ids:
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
                self.spawn_origin = next(iter(cur_positions.values()))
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
                        self.spawn_origin = next(iter(cur_positions.values()))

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
            # E: кадры без size (часть реплеев) не должны сдвигать центр 455 -> 450-догадку
            if cfg.FLAGS.evac_goals:
                if map_size is not None:
                    self.e_map_size = map_size
                else:
                    map_size = getattr(self, "e_map_size", None)
            # E: end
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

        # Обновляем якорь ближайшего прорыва и магистраль от спавна/тыла к центру
        safe_candidates = [] if cfg.FLAGS.field else [  # F: хребет нужен только A* к выходу
            c for c in (self.verified_safe or self.cells) if c not in self.walls and c not in self.known_traps
        ]
        if safe_candidates:
            best_c = min(safe_candidates, key=lambda c: manhattan(c, self.exit_pos))
            if self.best_progress_cell is None or manhattan(best_c, self.exit_pos) <= manhattan(self.best_progress_cell, self.exit_pos):
                # warm_replay: при тёплом старте хребет пересчитываем один раз в конце, а не на каждом кадре
                if (best_c != self.best_progress_cell or turn_no % 5 == 0) and not getattr(self, "warm_replay", False):
                    self.best_progress_cell = best_c
                    anchor_start = self.spawn_origin
                    if anchor_start is None and cur_mouse_pos_by_id:
                        anchor_start = max(cur_mouse_pos_by_id.values(), key=lambda c: manhattan(c, self.exit_pos))
                    if anchor_start is not None and anchor_start != best_c:
                        unverified_pens = {c: 0.5 for c in self.cells if c not in self.verified_safe}
                        spine = bfs_known_path(
                            anchor_start,
                            best_c,
                            self.walls,
                            set(self.known_traps),
                            self.cells,
                            penalties=unverified_pens,
                            max_expansions=4500,
                        )
                        if spine:
                            self.highway_cells.add(anchor_start)
                            self.highway_cells.update(spine)
        for p in cur_mouse_pos_by_id.values():
            if self.best_progress_cell is not None and manhattan(p, self.exit_pos) <= manhattan(self.best_progress_cell, self.exit_pos) + 3:
                if p not in self.known_traps and p not in self.walls:
                    self.highway_cells.add(p)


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
    costs: PathCosts | None = None,
) -> list[Vec2]:
    """Ищет кратчайший путь от start к goal (или ближайшей точке) по известным клеткам.

    costs=None — legacy (шаг 1.0 везде, один шаг в туман разрешён).
    """
    if start == goal:
        return []
    pens = penalties or {}
    forbid_fog = bool(costs and costs.forbid_fog)
    fog_step = costs.fog if costs else 1.0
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
            in_fog = bool(known_cells) and nxt not in known_cells
            if in_fog and (forbid_fog or cur not in known_cells):
                continue
            ng = cur_g + (fog_step if in_fog else 1.0) + pens.get(nxt, 0.0)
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
    costs: PathCosts | None = None,
) -> tuple[list[Vec2], bool, int]:
    """Optimistic A*: магистраль=0.58, безопасные тропы=0.72, открытая=1.0, туман=1.22."""
    start_h = manhattan(start, goal)
    if start == goal:
        return [], True, 0
    pens = penalties or {}
    safe = safe_cells or set()
    highway = highway_cells or set()
    c = costs or LEGACY_COSTS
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
                step_cost = c.highway
            elif nxt in safe:
                step_cost = c.safe
            elif not known_cells or nxt in known_cells:
                step_cost = c.known
            elif c.forbid_fog:
                continue
            else:
                step_cost = c.fog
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
    max_expansions: int = 8000,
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
                    d_exit = manhattan(nxt, exit_pos)
                    ang = math.atan2(nxt[1] - exit_pos[1], nxt[0] - exit_pos[0])
                    # Угловой сдвиг по/против часовой стрелки для параллельной разведки ворот кольца
                    ang_delta = (ang - base_ang + math.pi) % (2 * math.pi) - math.pi
                    orbit_bonus = orbit_sign * ang_delta * 18.0
                    score = dist * 0.55 + d_exit * 1.4 - orbit_bonus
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


def _must_evacuate(m: dict[str, Any], memory: "MapMemory", turn_no: int) -> bool:
    """Решение «нести монеты к выходу» (E: goals, иначе legacy-триггеры)."""
    evac_decision = goals.must_evacuate(m, memory, turn_no) if cfg.FLAGS.evac_goals else None
    if evac_decision is not None:
        return bool(evac_decision)
    pos = _pt(m.get("position")) or memory.exit_pos
    coins, _ = _pocket_counts(m)
    coin_cap, _ = _mouse_caps(m)
    hp = int(m.get("hp", 100))
    dist_to_exit = manhattan(pos, memory.exit_pos)
    return (
        coins >= coin_cap
        or (coins >= 2 and dist_to_exit <= 55)
        or (coins >= 1 and turn_no >= 790)
        or (coins >= 1 and hp <= 45 and dist_to_exit <= 95)
    )


def _unverified_budget(
    m: dict[str, Any], memory: "MapMemory", turn_no: int, others: set[str], explorer: bool = True
) -> int | None:
    """D: hp_policy.unverified_budget с глубиной (доля радиуса карты) и запасом времени из goals."""
    pos = _pt(m.get("position")) or memory.exit_pos
    r_frac = 1.0
    out_of_time = False
    if cfg.FLAGS.evac_goals:
        r_frac = math.hypot(pos[0] - memory.exit_pos[0], pos[1] - memory.exit_pos[1]) / max(1.0, goals.map_radius(memory))
        coins, _ = _pocket_counts(m)
        out_of_time = goals._out_of_time(coins, goals.est_turns_to_exit(m, memory), turn_no)
    stuck = int(memory.stuck_turns.get(str(m.get("id", "")), 0))
    return hp_policy.unverified_budget(m, r_frac, bool(others), stuck, out_of_time, explorer)


def _touches_fog(cell: Vec2, memory: "MapMemory") -> bool:
    """Клетка в тумане или соседствует с туманом (неизвестная клетка, не стена)."""
    if cell not in memory.cells:
        return True
    for dx, dy in ORTHO_STEPS:
        nb = (cell[0] + dx, cell[1] + dy)
        if nb not in memory.cells and nb not in memory.walls:
            return True
    return False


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
    costs: PathCosts | None = None,
    max_expansions: int = 5000,
) -> list[Vec2]:
    """Двухфазный навигатор: A* по магистрали к центру -> стабилизированный Ring-Breaker Frontier."""
    # Проверяем сохранённую цель фронтира, чтобы мыши не срывались в пинг-понг каждый ход
    locked = memory.locked_goal.get(mid)
    if costs and costs.forbid_fog:  # A: без тумана цель-фронтир (клетка в тумане) не преследуем
        locked = None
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
            costs=costs,
        )
        if locked_path:
            claimed_targets.add(locked[0])
            return locked_path
    elif locked is not None and (locked[1] <= turn_no or locked[0] in memory.cells or locked[0] in memory.walls):
        memory.locked_goal.pop(mid, None)

    if not force_frontier:
        path, reached, best_h = astar_optimistic_path(
            pos,
            memory.exit_pos,
            memory.walls,
            hard_avoid | blocked_targets,
            memory.cells,
            penalties=penalties,
            safe_cells=memory.safe_layer_override if memory.safe_layer_override is not None else memory.verified_safe,
            highway_cells=memory.highway_cells,
            costs=costs,
            max_expansions=max_expansions,
        )
        start_h = manhattan(pos, memory.exit_pos)
        # D: «прогресс», упирающийся в помеченный тупик или в известную клетку без тумана рядом
        # (A* упёрся в стену закрытой комнаты), — не прогресс: иначе мышь снова идёт в ближний к выходу
        # угол кармана и «красит» комнату (живой test-19, 620-820: 2 мыши с 11 монетами 200 ходов)
        dead_end = bool(path) and cfg.FLAGS.evac_goals and (
            goals.is_dead(memory, path[-1], turn_no)
            or (not (costs and costs.forbid_fog) and not goals.on_exit_route(memory, path[-1])
                and not _touches_fog(path[-1], memory))
        )
        # Если дошли до выхода или заметно приблизились — используем A* по магистрали
        if reached or (path and best_h <= start_h - 4 and not dead_end):
            return path

    # Фаза B: мышь упёрлась в длинную стену кольца или зациклилась — ищем ворота и фиксируем цель на 5 ходов
    frontier = [] if (costs and costs.forbid_fog) else bfs_ring_breaker_frontier(
        pos,
        memory.walls,
        hard_avoid,
        memory.cells,
        memory.exit_pos,
        claimed_targets,
        orbit_sign=memory.mouse_orbit_sign.get(mid, 1),
        blocked_targets=blocked_targets,
    )
    if frontier:
        memory.locked_goal[mid] = (frontier[-1], turn_no + 5)
        return frontier

    # Последний резерв: любой шаг к цели даже без прогресса по манхэттену
    path, _, _ = astar_optimistic_path(
        pos,
        memory.exit_pos,
        memory.walls,
        hard_avoid,
        memory.cells,
        penalties=penalties,
        safe_cells=memory.safe_layer_override if memory.safe_layer_override is not None else memory.verified_safe,
        highway_cells=memory.highway_cells,
        costs=costs,
        max_expansions=max_expansions,
    )
    return path


def _compute_role_profiles(
    ordered_mice: list[dict[str, Any]],
    memory: MapMemory,
    turn_no: int,
) -> dict[str, tuple[str, dict[str, float]]]:
    """Интерполирует и динамически распределяет роли отряда (с инвариантом лидера-первопроходца)."""
    profiles: dict[str, tuple[str, dict[str, float]]] = {}
    if not ordered_mice:
        return profiles

    # Вычисляем непрерывные веса каждой мыши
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
                if column.hidden_bag_value(cell, {"pocket": {"coins": coins}, "equipment": eq_map}, memory) > 0:
                    has_useful = True  # D: скрытое содержимое — подбор только в конце пути
                elif _bag_value(raw_eq, eq_map, need_cheese) > 0 and (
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


def _expected_dash_damage(attacker_pos: Vec2, enemy: dict[str, Any], stop_cell: Vec2) -> int:
    """Минимальный урон по цели при ударе с stop_cell с учётом facing врага и armor."""
    eq = enemy.get("equipment") or {}
    if isinstance(eq, dict) and int(eq.get("armor", 0) or 0) > 0:
        return 0
    ep = _pt(enemy.get("position")) or stop_cell
    e_facing = DIRS.get(str(enemy.get("facing", "")).lower())
    if e_facing is None:
        return 20
    # Вектор атаки от stop_cell к врагу
    ax, ay = ep[0] - stop_cell[0], ep[1] - stop_cell[1]
    dot = ax * e_facing[0] + ay * e_facing[1]
    if dot > 0:
        return 50  # В спину врага!
    if dot < 0:
        return 20  # В лицо врага
    return 30  # Сбоку


def recall_payload(state: dict[str, Any], mice: list[dict[str, Any]]) -> dict[str, Any]:
    """Отзыв отряда: по OpenAPI `recall` — поле верхнего уровня команды (command.Player), не мыши.

    Живой прогон test-12: {"id", "recall": true} у мыши сервер отверг ("empty command: no mouse paths
    provided"). Действия мышей при отзыве сервер пропускает, поэтому шлём безобидный поворот на месте.
    """
    cmds = [
        {"id": str(m.get("id")), "facing": str(m.get("facing") or "up")}
        for m in mice
        if m.get("id")
    ]
    return {"roundId": state.get("roundId", ""), "turnNo": int(state.get("turnNo") or 0), "recall": True, "mice": cmds}


def plan_moves_with_paths(
    state: dict[str, Any], memory: MapMemory | None = None
) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
    """Рассчитывает команды на ход для отряда мышей DatsEscape."""
    if memory is None:
        memory = MapMemory()
    memory.update(state)
    flags = cfg.FLAGS

    mice = state.get("mice") or []
    column.note_bag_visits(memory, mice, int(state.get("turnNo") or 0))  # D: мешок со скрытым содержимым, проверенный мышью
    enemies = state.get("enemy") or []
    turn_no = int(state.get("turnNo") or 0)
    if flags.trap_layer:
        traps.on_update(state, memory)
    # E: кольцо-магистраль и поле расстояний от выхода
    if flags.evac_goals:
        goals.on_update(state, memory)
    # E: end

    # --- B: шары ---
    ball_danger = balls.danger(state, memory, turn_no) if flags.ball_rails else None
    if ball_danger is not None:
        hard_balls, soft_balls = set(ball_danger.hard), set(ball_danger.soft)
        ball_penalties = dict(ball_danger.penalties)
        ball_no_stop = set(ball_danger.no_stop)
        ball_toll = set(ball_danger.toll)
    else:
        hard_balls, soft_balls = _ball_danger_zones(state, memory)
        ball_penalties = {c: 10.0 for c in memory.ball_lanes}
        ball_no_stop = set()
        ball_toll = set()

    # --- C: ловушки ---
    trap_state = traps.trap_sets(memory, turn_no) if flags.trap_layer else None
    if trap_state is not None:
        active_pits, active_teleports, inactive_traps = trap_state
    else:
        active_pits = {
            p for p, trig in memory.known_pits.items() if turn_no >= trig + 5
        }
        active_teleports = {
            p for p, trig in memory.known_teleports.items() if turn_no >= trig + 5
        }
        inactive_traps = {
            p for p, trig in memory.known_traps.items() if turn_no < trig + 5
        }
    memory.safe_layer_override = traps.safe_cells(memory) if flags.trap_layer else None
    # C: не заканчивать ход на неактивной известной ловушке (реактивируется под мышью)
    trap_no_stop: set[Vec2] = set(inactive_traps) if trap_state is not None else set()
    hard_avoid = active_pits | active_teleports | hard_balls
    if flags.field:  # F: поле расстояний до выхода (инкрементально, с бюджетом)
        field.on_update(state, memory, turn_no, trap_state, toll=ball_toll)
        home.on_update(memory, turn_no, {str(m.get("id", "")): p for m in mice for p in [_pt(m.get("position"))] if p})

    # Враги по каждой видящей мыши + зоны угрозы боеспособных врагов
    enemies_by_mouse: dict[str, list[dict[str, Any]]] = {}
    enemy_threat_cells: set[Vec2] = set()
    enemy_positions: set[Vec2] = set()
    for en in enemies:
        ep = _pt(en.get("position"))
        if ep is None:
            continue
        enemy_positions.add(ep)
        for sid in en.get("seenBy") or ():
            enemies_by_mouse.setdefault(str(sid), []).append(en)
        if int(en.get("dashCooldown") or 0) <= 1:
            ef = DIRS.get(str(en.get("facing", "")).lower())
            if ef is not None:
                for step in range(1, 6):
                    enemy_threat_cells.add((ep[0] + ef[0] * step, ep[1] + ef[1] * step))
    # E: угрозы (видимые + недавно ушедшие из вида), липкий единственный ответчик
    combat_ctx = combat.on_update(state, memory, mice, turn_no) if flags.combat else None

    claimed_targets: set[Vec2] = set()
    scout_paths: dict[str, list[Vec2]] = {}  # D: полные пути разведчиков этого хода (расхождение второго)
    reserved_ends: set[Vec2] = set()
    stationary_cells: set[Vec2] = set()
    all_positions: dict[str, Vec2] = {}
    for m in mice:
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if mid and pos is not None:
            all_positions[mid] = pos

    # This blocked-cell union is constant during the ordering pass. Building it
    # inside _free_neighbors copied the full explored wall set once per mouse.
    taken_for_spacing = memory.walls | hard_avoid | set(all_positions.values()) | enemy_positions

    def _free_neighbors(pos: Vec2) -> int:
        return sum(
            1
            for dx, dy in ORTHO_STEPS
            if (pos[0] + dx, pos[1] + dy) not in taken_for_spacing
        )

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
    memory.mouse_roles = {}
    role_profiles = _compute_role_profiles(ordered, memory, turn_no)
    column_plan = None
    cheese_ways: dict[str, list[Vec2]] = {}
    fplan: fieldnav.FieldPlan | None = None
    if flags.field:  # F: роли и двери вместо колонны
        evacuating = {str(m.get("id", "")) for m in ordered if _must_evacuate(m, memory, turn_no)}
        rails.on_update(memory, all_positions, ball_danger.rails if ball_danger is not None else [], turn_no)
        fplan = fieldnav.plan_turn(ordered, memory, evacuating, hard_avoid, ball_toll)
        if fplan is not None:
            ordered = fieldnav.order(fplan, ordered, memory)
            if flags.hp_policy:  # A: за сыром, пока крюк дешевле лишнего люка
                late = {str(m.get("id", "")) for m in ordered  # и на известной дороге к выходу
                        if goals._out_of_time(_pocket_counts(m)[0], max(goals.est_turns_to_exit(m, memory), home.turns(memory, m)), turn_no)}
                cheese_ways = hp_policy.cheese_ways(
                    ordered, memory, lambda mid: home.field_for(memory, mid), fplan.shut, hard_avoid, {**ball_penalties, **{c: 14.0 for c in soft_balls}},
                    late, turn_no,
                )
                claimed_targets.update(way[-1] for way in cheese_ways.values())
    elif flags.column:  # D: эвакуирующиеся не разведывают и не держат поводок разведчика
        evacuating = {str(m.get("id", "")) for m in ordered if _must_evacuate(m, memory, turn_no)}
        column_plan = column.plan_turn(ordered, memory, turn_no, evacuating)
    if column_plan is not None:  # D: стабильный порядок — разведчик планирует первым
        ordered = column.order(column_plan, ordered, memory)

    # D: кто может проверять клетки за других (бюджет риска hp_policy.unverified_budget)
    pioneers = {str(m.get("id", "")) for m in mice if column.can_scout(m)}
    if column_plan is not None:
        pioneers |= set(column_plan.scouts)  # запасной разведчик (hp <= 50) тоже «проверяет за других»

    # --- E: отзыв всего отряда ---
    squad_recall = goals.squad_recall(mice, memory, turn_no) if flags.evac_goals else None
    if squad_recall or (flags.evac_goals and fplan is not None and escape.hopeless(mice, memory, turn_no, active_pits, active_teleports, ball_toll)):
        return recall_payload(state, mice), {}

    for idx_m, m in enumerate(ordered):
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if not mid or pos is None:
            continue
        role, r_weights = role_profiles.get(mid, ("SCOUT", {"explore": 0.8, "loot": 0.5, "evac": 0.2, "guard": 0.2}))
        memory.mouse_roles[mid] = role
        col_role = column.role_of(column_plan, mid) if column_plan is not None else None  # D:
        if col_role is not None:  # D: метка SCOUT/FOLLOWER/SOLO; разведчик и SOLO ведут себя как PATHFINDER
            memory.mouse_roles[mid] = col_role
            role = "PATHFINDER" if col_role in (column.SCOUT, column.SOLO) else col_role
        f_role = fplan.roles.get(mid) if fplan is not None else None  # F:
        if f_role is not None:
            memory.mouse_roles[mid] = f_role
            role = "PATHFINDER" if f_role == fieldnav.EXPLORER else f_role

        # Детектор застревания и пинг-понга (осцилляция между 2-4 клетками)
        trail = memory.recent_trail.setdefault(mid, deque(maxlen=12))
        trail.append(pos)
        is_oscillating = len(trail) >= 8 and len(set(trail)) <= 4
        if memory.last_pos.get(mid) == pos or is_oscillating:
            memory.stuck_turns[mid] = memory.stuck_turns.get(mid, 0) + 1
            if memory.stuck_turns[mid] >= 2 or is_oscillating:
                prev_goal = memory.last_goal.get(mid)
                if prev_goal is not None:
                    memory.failed_targets.setdefault(mid, {})[prev_goal] = turn_no + 12
        else:
            memory.stuck_turns[mid] = 0
        memory.last_pos[mid] = pos
        recent_set = set(trail) - {pos}
        mouse_failed = {c for c, exp in memory.failed_targets.get(mid, {}).items() if exp > turn_no}
        # D: тупики — мышь, которая сама выбирает путь (не ведомый), крутится в исчерпанном кармане:
        # район помечается, туман на его границе — проваленные цели, этот ход — сразу фронтир
        dead_linger = False
        if flags.evac_goals and col_role != column.FOLLOWER and f_role is None:  # F: тупики гасит само поле
            held = (getattr(memory, "column_state", None) or {}).get("leash", {}).get(mid, {}).get("held", 0)
            dead_linger = goals.deadend_update(mid, pos, memory, turn_no, moving_ok=not held)
            mouse_failed |= goals.dead_targets(memory, turn_no)

        hp = int(m.get("hp", 100))
        speed = max(1, int(m.get("speed", 5)))
        coins, cheese = _pocket_counts(m)
        coin_cap, cheese_cap = _mouse_caps(m)
        eq_map = m.get("equipment") if isinstance(m.get("equipment"), dict) else {}
        dash_cd = int(m.get("dashCooldown") or m.get("attackCooldown") or 0)

        def _go(way: list[Vec2]) -> None:
            reserved_ends.add(way[-1])
            all_positions.pop(mid, None)
            memory.last_sent_paths[mid] = way
            commands.append({"id": mid, "path": [list(p) for p in way]})
            bot_paths[mid] = [list(pos), *[list(p) for p in way]]

        def _leave_cell() -> bool:
            """Сойти с рельсы/известной ловушки на ближайшую безопасную клетку; False — некуда."""
            avoid = active_pits | active_teleports | hard_balls | stationary_cells | enemy_positions
            taken = set(all_positions.values()) | reserved_ends | avoid | ball_no_stop | set(memory.known_traps)
            tries = [(avoid, taken | soft_balls), (avoid, taken)]
            if pos in hard_balls:  # удар в этот ход уже не миновать, а бьёт шар раз за ход: можно и вдоль рельсы
                tries.append((avoid - hard_balls, taken))
            for ban, stops in tries:
                way = balls.escape_path(pos, speed, memory, ban, stops, column.safe_layer(memory))
                if way:
                    _go(way)
                    return True
            return False

        under_ball = pos in hard_balls or pos in soft_balls  # шар пройдёт здесь в этот ход или в следующий
        # Шар ударит снова, а ловушка — в начале следующего, до лечения и движения: сначала сойти
        trap_due = pos in memory.known_traps and turn_no + 1 >= memory.known_traps[pos] + traps.REACTIVATE_AFTER

        # --- A: лечение ---
        heal_cmd = hp_policy.heal_command(m, bool(enemies_by_mouse.get(mid))) if flags.hp_policy else None
        if heal_cmd is not None:
            if heal_cmd:
                if (under_ball or trap_due) and _leave_cell():
                    continue
                commands.append(heal_cmd)
                reserved_ends.add(pos)
                stationary_cells.add(pos)
                continue

        # Стоимости пути для этой мыши (C -> A -> D)
        costs = PathCosts()
        if flags.trap_layer:
            traps.adjust_costs(costs, m, memory)
        if flags.hp_policy:
            hp_policy.adjust_costs(costs, m, memory)
        if flags.column:
            column.adjust_costs(column_plan, m, costs, memory)
        path_costs = None if costs == LEGACY_COSTS else costs

        # 1. Лечение: 75 HP сносит 1 шар, поэтому лечимся при hp <= 75 заранее
        if heal_cmd is None and hp <= 75 and cheese > 0:
            heal_amt = 2 if (hp <= 25 and cheese >= 2 and (coins >= 1 or bool(enemies_by_mouse.get(mid)))) else 1
            commands.append({"id": mid, "heal": heal_amt})
            reserved_ends.add(pos)
            stationary_cells.add(pos)
            continue

        dist_to_exit = manhattan(pos, memory.exit_pos)
        has_gear = any(int(eq_map.get(k, 0) or 0) > 0 for k in ("boots", "cap", "armor", "belt"))
        # Отзыв единственной пустой смертельно раненой мыши далеко от выхода ради быстрого респавна отряда
        if squad_recall is None and len(mice) == 1 and hp <= 30 and cheese == 0 and coins == 0 and not has_gear and dist_to_exit > 120:
            return recall_payload(state, mice), {}

        # Формируем матрицу мягких штрафов для A*
        penalties: dict[Vec2, float] = dict(ball_penalties)
        for c in soft_balls:
            penalties[c] = penalties.get(c, 0.0) + 14.0
        for c in inactive_traps:
            penalties[c] = penalties.get(c, 0.0) + 4.0
        for c in recent_set if f_role is None else ():  # F: поле не качается — след не штрафуем
            penalties[c] = penalties.get(c, 0.0) + 0.65
        if coins > 0 or hp < 85:
            for c in enemy_threat_cells if combat_ctx is None else combat.threat_cells(combat_ctx, m):  # E: со сроком
                penalties[c] = penalties.get(c, 0.0) + 12.0
        if flags.hp_policy and f_role is None:  # A: при критическом HP штрафуем непроверенные клетки (и в BFS, и в A*)
            hp_policy.adjust_penalties(penalties, m, memory)
        if col_role == column.SCOUT:  # D: второй разведчик не идёт путём ведущего
            column.diverge_penalties(column_plan, mid, penalties, scout_paths, memory)
        if flags.evac_goals and col_role != column.FOLLOWER and f_role is None:  # D: штраф помеченных тупиков
            goals.deadend_penalties(penalties, memory, turn_no)

        for c in ball_toll:  # цена рельсы уже в поле D
            if c != pos:
                penalties.pop(c, None)

        # Союзники могут проходить друг сквозь друга по пути, запрещаем только клетки уже стоящих на месте мышей
        base_avoid_without_tp = active_pits | hard_balls | stationary_cells
        mouse_hard_avoid = base_avoid_without_tp | active_teleports

        # 2. Выгодный атакующий рывок (голова при рывке НЕ поворачивается!)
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
                stop_cell = (ep[0] - facing_vec[0], ep[1] - facing_vec[1])
                if (
                    stop_cell in memory.walls
                    or stop_cell in mouse_hard_avoid
                    or stop_cell in reserved_ends
                    or stop_cell in trap_no_stop  # C:
                    or stop_cell in enemy_positions
                    or ((column_plan is not None or fplan is not None) and any(p == stop_cell for o, p in all_positions.items() if o != mid))  # D:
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
                if combat_ctx is not None:  # E: дерётся один ответчик; монетоносцы и hp<=50 — никогда
                    if not combat.dash_ok(combat_ctx, m, en, exp_dmg, stop_cell):
                        continue
                elif not (is_free_kill or is_rich_target or is_guardian_brawl or is_safe_brawl):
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
                        costs=path_costs,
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

        # Нет прогресса у рельсы: план прохода на несколько ходов (окно -> один удар -> рельса закрыта, объезд)
        # Враг срока не продлевает: у уклонения свой запас ходов (combat), стоя у рельсы его не тратят
        if fplan is not None:
            others = (set(all_positions.values()) - {pos}) | reserved_ends | enemy_positions
            crossing = rails.crossing(m, memory, turn_no, others, stationary_cells | enemy_positions)
            if crossing is not None and (crossing.path or crossing.heal or not enemies_by_mouse.get(mid)):
                if crossing.path:
                    _go(crossing.path)
                else:
                    reserved_ends.add(pos)
                    stationary_cells.add(pos)
                    look = _dir_name(crossing.rail[0] - pos[0], crossing.rail[1] - pos[1])
                    commands.append({"id": mid, "heal": crossing.heal} if crossing.heal else {"id": mid, "facing": look})
                continue

        # 3. Выбор цели с интерполяцией ролей: Эвакуация / Death-Drop / Лут / Магистраль к центру
        must_evacuate = _must_evacuate(m, memory, turn_no)
        # Если отряд почти выбит (<=2 мышей) далеко от центра и дойти с грузом нереально -> добираем лут ближе к трассе (Death-Drop)
        death_drop_mode = (
            len(mice) <= 2
            and dist_to_exit > 85
            and hp <= 50
            and cheese == 0
            and (coins >= 1 or has_gear)
            and coins < coin_cap
        )

        # Плавный радиус отклонения за лутом (чем меньше карман заполнен и выше loot_w, тем дальше заходим за лутом)
        if must_evacuate and coins >= coin_cap:
            max_loot_dist = 0
        elif death_drop_mode:
            max_loot_dist = 16
        elif must_evacuate:
            max_loot_dist = 4 if coins >= 2 else 7
        else:
            fill_ratio = coins / max(1, coin_cap)
            base_dev = 3.0 if "PATH" in role and fill_ratio < 0.2 else (4.0 + r_weights["loot"] * 14.0 * (1.0 - fill_ratio * 0.55))
            max_loot_dist = int(round(max(2.0, min(22.0, base_dev))))
        detour = goals.max_loot_detour(m, memory, turn_no, must_evacuate) if flags.evac_goals else None
        if detour is not None:
            max_loot_dist = detour

        full_path: list[Vec2] = []
        # D: второй разведчик — урезанный A* к выходу (два A* по 5000 раскрытий удваивали время хода)
        inward_cap = column.SECOND_SCOUT_EXPANSIONS if column.is_second_scout(column_plan, mid) else 5000
        if col_role == column.SOLO:  # D: SOLO-мышей бывает 3-4 — урезанный A*, иначе пики хода (test-19)
            inward_cap = column.SECOND_SCOUT_EXPANSIONS
        elif fplan is not None:  # F: волна поля накрыла весь отряд — сюда попадают все разом (пик 312 мс): раскрытия делим
            inward_cap //= len(mice)
        # D: ведомый идёт только по безопасному слою (лут -> выход -> за разведчиком)
        col_path = column.follower_path(
            column_plan, m, memory, mouse_hard_avoid, penalties, claimed_targets, bool(must_evacuate)
        ) if column_plan is not None else None
        f_nav: list[Vec2] | None = None
        if f_role is not None and fplan is not None:  # F: None — закрытый карман / нет поля: ветки ниже
            # Раненый «запасной» разведчик ходит как эвакуант (слой прежде тумана): иначе смена роли на
            # границе зоны эвакуации качала бы его между двумя дорогами
            if mid in cheese_ways and not stationary_cells.isdisjoint(cheese_ways[mid]):
                del cheese_ways[mid]
            if mid in cheese_ways:
                col_path = f_nav = cheese_ways[mid]
            elif f_role == fieldnav.EXPLORER and not column.is_retreat(m):
                f_nav = fieldnav.explorer_path(fplan, m, memory, mouse_hard_avoid, penalties, speed)
            else:
                f_nav = fieldnav.follower_path(
                    fplan, m, memory, mouse_hard_avoid, penalties, claimed_targets, bool(must_evacuate)
                )
                # Разведчик впереди всех, а край слоя занят ведомым, который ждёт его же: идём насквозь и дальше
                if f_role == fieldnav.EXPLORER and f_nav and len(f_nav) < speed and f_nav[-1] in all_positions.values():
                    f_nav = f_nav + (fieldnav.descend(m, f_nav[-1], memory, mouse_hard_avoid | fplan.shut(mid), penalties) or [])
                f_role = fplan.roles[mid]
                memory.mouse_roles[mid] = f_role
                col_path = f_nav
            if f_nav is None:  # карман без выхода: прорваться через ловушку
                way = escape.breakout(m, pos, memory, active_pits, active_teleports, hard_balls | stationary_cells)
                if way:
                    f_nav = col_path = way

        def _inward(**kw: Any) -> list[Vec2]:
            if f_nav is not None:  # F:
                return f_nav
            return _choose_inward_path(
                pos, mid, memory, mouse_hard_avoid, penalties, claimed_targets, mouse_failed, turn_no=turn_no,
                costs=path_costs, max_expansions=inward_cap, **kw,
            )

        def _loot_far(cell: Vec2, d: int) -> bool:
            # F: разведчик не гонится за лутом, до которого по известным клеткам далеко (за стеной)
            if f_nav is None:
                return False
            n = fieldnav.loot_steps(fplan, mid, cell, memory)
            return n is None or n > 2 * d + 2

        if col_path is not None:  # D:
            full_path = col_path
            if full_path:
                memory.last_goal[mid] = full_path[-1]
        elif f_nav is None and (is_oscillating or dead_linger or memory.stuck_turns.get(mid, 0) >= 3):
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
                costs=path_costs,
                max_expansions=inward_cap,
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
                    penalties=penalties, costs=path_costs
                )
                if not full_path and manhattan(pos, nearest_tp) == 1 and nearest_tp not in memory.walls:
                    full_path = [nearest_tp]
            if full_path:
                memory.last_goal[mid] = full_path[-1]
        elif must_evacuate:
            # На эвакуации: подбираем сыр при hp <= 75, а также ценный лут прямо рядом (в пределах max_loot_dist)
            opportunistic_goal: Vec2 | None = None
            if hp <= 75 and cheese == 0:
                best_ch_d = 7
                for ch_pos in memory.cheese:
                    if ch_pos in claimed_targets or ch_pos in mouse_hard_avoid or ch_pos in mouse_failed:
                        continue
                    d = manhattan(pos, ch_pos)
                    if d < best_ch_d and not _loot_far(ch_pos, d):
                        best_ch_d = d
                        opportunistic_goal = ch_pos
            if opportunistic_goal is None and coins < coin_cap:
                for eq_pos, (eq_type, raw_eq) in memory.equipment.items():
                    if eq_pos in claimed_targets or eq_pos in mouse_hard_avoid or eq_pos in mouse_failed:
                        continue
                    if manhattan(pos, eq_pos) <= max(2, max_loot_dist) and not _loot_far(eq_pos, manhattan(pos, eq_pos)):
                        if eq_type == "bags" and (
                            (_bag_value(raw_eq, eq_map, cheese < cheese_cap) > 0 and int(raw_eq.get("coins", 0) or 0) > 0)
                            or column.hidden_bag_value(eq_pos, m, memory) > 0  # D: скрытое содержимое
                        ):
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
                        if (best_c is None or dc < best_c[0]) and not _loot_far(c_pos, dc):
                            best_c = (dc, c_pos)
                if best_c is not None:
                    opportunistic_goal = best_c[1]
            if opportunistic_goal is not None:
                claimed_targets.add(opportunistic_goal)
                memory.last_goal[mid] = opportunistic_goal
                full_path = bfs_known_path(
                    pos, opportunistic_goal, memory.walls, mouse_hard_avoid, memory.cells, penalties=penalties, costs=path_costs
                )
            else:
                full_path = _inward()
                if full_path:
                    memory.last_goal[mid] = full_path[-1]
        else:
            candidates: list[tuple[float, Vec2]] = []
            need_cheese = cheese < cheese_cap

            for eq_pos, (eq_type, raw_eq) in memory.equipment.items():
                if eq_pos in claimed_targets or eq_pos in mouse_hard_avoid or eq_pos in mouse_failed:
                    continue
                d = manhattan(pos, eq_pos)
                if (d > max_loot_dist and not death_drop_mode) or _loot_far(eq_pos, d):
                    continue
                if eq_type == "bags":
                    val = _bag_value(raw_eq, eq_map, need_cheese) or column.hidden_bag_value(eq_pos, m, memory)  # D:
                    if val <= 0:
                        continue
                else:
                    sing = EQ_SINGULAR.get(eq_type)
                    if sing and int(eq_map.get(sing, 0) or 0) > 0:
                        continue
                    val = 24.0 if eq_type in ("boots", "caps") else 14.0
                val *= 0.8 + 0.6 * r_weights["loot"]
                candidates.append((val / (d + 1.0), eq_pos))

            if coins < coin_cap:
                for c_pos, amt in memory.coins.items():
                    if c_pos in claimed_targets or c_pos in mouse_hard_avoid or c_pos in mouse_failed:
                        continue
                    d = manhattan(pos, c_pos)
                    if d > max_loot_dist or _loot_far(c_pos, d):
                        continue
                    coin_mult = 24.0 + 14.0 * r_weights["loot"]
                    candidates.append(((coin_mult * amt) / (d + 1.0), c_pos))

            if need_cheese:
                for ch_pos, amt in memory.cheese.items():
                    if ch_pos in claimed_targets or ch_pos in mouse_hard_avoid or ch_pos in mouse_failed:
                        continue
                    d = manhattan(pos, ch_pos)
                    if (d > max_loot_dist and not (hp <= 75 and cheese == 0)) or _loot_far(ch_pos, d):
                        continue
                    if hp <= 75 and cheese == 0:
                        cheese_weight = 42.0
                    elif cheese == 0:
                        cheese_weight = 18.0
                    else:
                        cheese_weight = 5.0
                    candidates.append(((cheese_weight * amt) / (d + 1.0), ch_pos))

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                chosen_goal = candidates[0][1]
                claimed_targets.add(chosen_goal)
                memory.last_goal[mid] = chosen_goal
                full_path = bfs_known_path(
                    pos, chosen_goal, memory.walls, mouse_hard_avoid, memory.cells, penalties=penalties, costs=path_costs
                )
            else:
                full_path = _inward(force_frontier=("SCOUT" in role and turn_no % 6 == 0))
                if full_path:
                    memory.last_goal[mid] = full_path[-1]

        if col_role == column.SCOUT:  # D:
            scout_paths[mid] = full_path
        step_path = full_path[:speed]
        if flags.hp_policy and col_role != column.FOLLOWER and f_role != fieldnav.FOLLOWER and mid not in cheese_ways:  # D: бюджет непроверенных клеток за ход (люк убьёт)
            # F: раненый ждёт только разведчика рядом и впереди — далёкий слой перед ним не вырастит
            others = fieldnav.pioneers_ahead(fplan, mid, memory) if f_role is not None and fplan is not None else pioneers - {mid}
            step_path = hp_policy.trim_unverified(
                step_path, column.safe_layer(memory),
                _unverified_budget(m, memory, turn_no, others, explorer=f_role == fieldnav.EXPLORER if f_role is not None else col_role in (None, column.SCOUT)),
            )
        if col_role == column.SCOUT and not must_evacuate:  # D: поводок — не отрываться от ведомых
            step_path = column.leash_trim(column_plan, mid, step_path, memory)

        # Останавливаемся ровно на клетке эвакуации 5x5, чтобы не проскочить её сквозь
        stopped_on_exit = False
        if memory.exit_cells and (must_evacuate or coins > 0):
            for idx_step, cell in enumerate(step_path):
                if cell in memory.exit_cells:
                    step_path = step_path[: idx_step + 1]
                    stopped_on_exit = True
                    break

        other_waiting = {p for oid, p in all_positions.items() if oid != mid}
        blocked_stops = reserved_ends | other_waiting | stationary_cells | enemy_positions | hard_balls | ball_no_stop | trap_no_stop  # C: trap_no_stop
        if fplan is not None:
            blocked_stops |= soft_balls  # шар придёт сюда следующим ходом: уйти без удара уже не выйдет (rails.py ждёт окна)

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

            if ball_danger is not None and hp > balls.HIT_DMG and not int(eq_map.get("cap", 0) or 0):
                step_path = balls.stop_behind(step_path, pos, ball_danger.maybe, blocked_stops, column.safe_layer(memory))

        wanted = list(step_path)  # E: до обрезки — combat обойдёт врага, если весь путь упёрся в него
        # Запрещаем конечную клетку, занятую другой походившей или ждущей мышью (убираем коллизии)
        while step_path and step_path[-1] in blocked_stops:
            step_path.pop()

        # Если путь в узком коридоре обнулился из-за встречных союзников — уступаем шаг в безопасный карман
        if not step_path and full_path and full_path[0] in (reserved_ends | other_waiting | stationary_cells):
            aside_candidates = []
            for dx, dy in ORTHO_STEPS:
                nb = (pos[0] + dx, pos[1] + dy)
                if nb in memory.walls or nb in mouse_hard_avoid or nb in blocked_stops:
                    continue
                if memory.cells and nb not in memory.cells:
                    continue
                aside_candidates.append((manhattan(nb, memory.exit_pos), nb))
            if aside_candidates:
                aside_candidates.sort(key=lambda x: x[0])
                step_path = [aside_candidates[0][1]]

        if combat_ctx is not None:  # E: конечная клетка хода вне досягаемости врагов, не на клетках союзников
            step_path = combat.evade(
                combat_ctx, m, pos, step_path, speed, memory,
                mouse_hard_avoid | enemy_positions | stationary_cells, blocked_stops | reserved_ends, column.safe_layer(memory),
                wanted=wanted,
            )

        # Клетка за рельсой ещё не видна: вдруг там стена, и мышь встанет под шар. Сначала посмотреть туда
        blind = next((k for k, c in enumerate(step_path) if c not in memory.cells and {c, *step_path[max(0, k - 1):k]} & ball_toll), None)
        if blind is not None:
            while blind and step_path[blind - 1] in blocked_stops:
                blind -= 1
            rail = step_path[blind]
            step_path = step_path[:blind]
            if not step_path and pos not in ball_toll:
                commands.append({"id": mid, "facing": _dir_name(rail[0] - pos[0], rail[1] - pos[1])})
                reserved_ends.add(pos)
                stationary_cells.add(pos)
                continue

        # Путь через рельсу, а удар убил бы: сперва лечимся (без сыра fieldnav такой путь не даёт)
        bites = balls.heal_to_cross(hp, cheese) if step_path and not ball_toll.isdisjoint(step_path) else 0
        if bites:
            commands.append({"id": mid, "heal": bites})
            reserved_ends.add(pos)
            stationary_cells.add(pos)
            continue
        # Ждать на известной ловушке (перезарядится под мышью) и под шаром нельзя, кто бы ни решил стоять
        if not step_path and (pos in memory.known_traps or under_ball or pos in ball_no_stop) and _leave_cell():
            continue

        if step_path:
            reserved_ends.add(step_path[-1])
            all_positions.pop(mid, None)
            memory.last_sent_paths[mid] = step_path
            commands.append({"id": mid, "path": [list(p) for p in step_path]})
            bot_paths[mid] = [list(pos), *[list(p) for p in step_path]]
        else:
            reserved_ends.add(pos)
            stationary_cells.add(pos)
            # Если стоим — поворачиваемся (facing без path!) в сторону тумана или центра
            best_dir: Vec2 | None = None
            for dx, dy in ORTHO_STEPS:
                nxt = (pos[0] + dx, pos[1] + dy)
                if nxt not in memory.cells and nxt not in memory.walls:
                    best_dir = (dx, dy)
                    break
            if best_dir is None:
                best_dir = (memory.exit_pos[0] - pos[0], memory.exit_pos[1] - pos[1])
            best_dir = combat.brace_dir(combat_ctx, pos) or best_dir  # E: стоим — лицом к угрозе (лоб 20, не спина 50)
            if best_dir != (0, 0):
                commands.append({"id": mid, "facing": _dir_name(best_dir[0], best_dir[1])})

    _break_jam(mice, commands, bot_paths, memory, hard_balls | soft_balls)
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
