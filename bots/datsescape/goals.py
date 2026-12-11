"""E. Цели и эвакуация (флаг FLAGS.evac_goals). None = legacy.

Геометрия (по реплеям test-2..6, size=[911,911]): центр (455,455) = size//2, радиус карты R≈449,
внешнее кольцо-коридор r≈436..439, среднее кольцо r≈219..222 (≈0.49R), стены колец на r≈218/224 и 434/441.

Оценка пути до центра в ходах: поле BFS-расстояний от клеток выхода по известным клеткам
(пересчёт раз в FIELD_EVERY ходов), иначе евклид * TORTUOSITY (лабиринт + туман).
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

try:
    from . import config as cfg
except ImportError:  # pragma: no cover
    import config as cfg  # type: ignore[no-redef]

TORTUOSITY = 1.6        # во сколько раз реальный путь длиннее евклида до центра
FIELD_EVERY = 10        # пересчёт поля расстояний от выхода раз в N ходов
INNER_FRAC = 0.5        # мышь внутри среднего кольца (r <= 0.5R) — всегда к выходу
RING_BAND = (0.3, 0.7)  # где ищем среднее кольцо (доля R)
RING_MIN_CELLS = 12     # радиус-кольцо: >= клеток на этом целом радиусе ...
RING_WALL_RATIO = 0.1   # ... и стен не больше 10% от клеток
EVAC_SHORT_TURNS = 30   # coins>=3 и до центра <= 30 ходов -> домой
EVAC_NEAR_TURNS = 15    # coins>=2 и <= 15 ходов
EVAC_HURT_TURNS = 20    # coins>=1, hp<=45 и <= 20 ходов
TIME_FACTOR = 1.25      # запас на "мало ходов осталось": left <= est*1.25 + 15
TIME_MARGIN = 15
RESPAWN_DELAY = 5
RECALL_HP = 50
RECALL_MIN_TURNS = 40   # отзываем только далеко (>= 40 ходов до центра)


class _GoalState:
    def __init__(self, round_id: str) -> None:
        self.round_id = round_id
        self.seen_cells: set = set()
        self.seen_walls: set = set()
        self.ring_cells_by_r: dict = {}   # целый радиус -> клетки в полосе RING_BAND
        self.cell_cnt: dict = {}
        self.wall_cnt: dict = {}
        self.ring_radii: set = set()
        self.ring_cells: set = set()
        self.field: dict = {}
        self.field_turn = -10**9
        self.max_r = 0.0


def _gs(memory: Any) -> _GoalState:
    st = getattr(memory, "e_goals", None)
    if st is None or st.round_id != memory.round_id:
        st = _GoalState(memory.round_id)
        memory.e_goals = st
    return st


def _radius(p: Any, c: Any) -> float:
    return math.hypot(p[0] - c[0], p[1] - c[1])


def map_radius(memory: Any) -> float:
    """Радиус круглой карты: по центру (size//2) или по самой дальней известной клетке."""
    ex, ey = memory.exit_pos
    if min(ex, ey) > 20:
        return min(ex, ey) * 0.987  # 455 -> 449
    return max(10.0, _gs(memory).max_r)


def _pt(raw: Any) -> Any:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


def on_update(state: dict[str, Any], memory: Any) -> None:
    """После memory.update: кольцо-магистраль (инкрементально) и поле расстояний от выхода."""
    st = _gs(memory)
    centre = memory.exit_pos
    big_r = map_radius(memory)
    lo, hi = RING_BAND[0] * big_r, RING_BAND[1] * big_r
    touched: set = set()
    for raw in state.get("cells") or ():
        p = _pt(raw)
        if p is None or p in st.seen_cells:
            continue
        st.seen_cells.add(p)
        r = _radius(p, centre)
        if r > st.max_r:
            st.max_r = r
        if lo <= r <= hi:
            ri = int(round(r))
            st.cell_cnt[ri] = st.cell_cnt.get(ri, 0) + 1
            st.ring_cells_by_r.setdefault(ri, []).append(p)
            touched.add(ri)
    for raw in state.get("walls") or ():
        p = _pt(raw)
        if p is None or p in st.seen_walls:
            continue
        st.seen_walls.add(p)
        r = _radius(p, centre)
        if lo <= r <= hi:
            ri = int(round(r))
            st.wall_cnt[ri] = st.wall_cnt.get(ri, 0) + 1
            touched.add(ri)
    blocked = memory.walls
    traps = memory.known_traps
    for ri in touched:
        cells = st.cell_cnt.get(ri, 0)
        is_ring = cells >= RING_MIN_CELLS and st.wall_cnt.get(ri, 0) <= cells * RING_WALL_RATIO
        if is_ring:
            st.ring_radii.add(ri)
            for p in st.ring_cells_by_r.get(ri, ()):
                if p not in st.ring_cells and p not in blocked and p not in traps:
                    st.ring_cells.add(p)
                    memory.highway_cells.add(p)

    turn_no = int(state.get("turnNo") or 0)
    if turn_no - st.field_turn >= FIELD_EVERY or turn_no < st.field_turn:
        st.field_turn = turn_no
        st.field = _exit_field(memory)


def _exit_field(memory: Any) -> dict:
    """BFS от клеток выхода по известным проходимым клеткам (только связная с выходом компонента)."""
    known = memory.cells
    walls = memory.walls
    dist: dict = {}
    q: deque = deque()
    for c in memory.exit_cells:
        if c not in walls:
            dist[c] = 0
            q.append(c)
    while q:
        cur = q.popleft()
        d = dist[cur] + 1
        x, y = cur
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nxt in dist or nxt not in known or nxt in walls:
                continue
            dist[nxt] = d
            q.append(nxt)
    return dist


def est_cells_to_exit(pos: Any, memory: Any) -> float:
    st = _gs(memory)
    d = st.field.get(pos)
    if d is not None:
        return float(d)
    return max(0.0, _radius(pos, memory.exit_pos) - 2.0) * TORTUOSITY


def est_turns_to_exit(mouse: dict[str, Any], memory: Any) -> int:
    pos = _pt(mouse.get("position"))
    if pos is None:
        return 10**6
    speed = max(1, int(mouse.get("speed", 5) or 5))
    return int(math.ceil(est_cells_to_exit(pos, memory) / speed))


def turns_left(turn_no: int) -> int:
    return max(0, int(cfg.PARAMS.round_turns) - int(turn_no))


def in_inner_zone(pos: Any, memory: Any) -> bool:
    return pos is not None and _radius(pos, memory.exit_pos) <= INNER_FRAC * map_radius(memory)


def _coins_cap(mouse: dict[str, Any]) -> tuple:
    pocket = mouse.get("pocket") or {}
    coins = int(pocket.get("coins", 0) or 0) if isinstance(pocket, dict) else 0
    cheese = int(pocket.get("cheese", 0) or 0) if isinstance(pocket, dict) else 0
    eq = mouse.get("equipment") if isinstance(mouse.get("equipment"), dict) else {}
    cap = 7 if int(eq.get("belt", 0) or 0) > 0 else 5
    return coins, cheese, cap


def _out_of_time(coins: int, est: int, turn_no: int) -> bool:
    return coins >= 1 and turns_left(turn_no) <= est * TIME_FACTOR + TIME_MARGIN


RECALL_MAX_EXCLUSIVE = 3  # отзыв разрешён при числе мышей < 3


def squad_recall(mice: list[dict[str, Any]], memory: Any, turn_no: int) -> bool | None:
    """True — отозвать весь отряд; False — не отзывать (legacy-отзыв тоже выключен); None — legacy."""
    # Сервер: "recall needs fewer than 3 active mice" (живой тест test-12), правила говорят <=3 — верим серверу
    if not mice or len(mice) >= RECALL_MAX_EXCLUSIVE:
        return False
    for m in mice:
        coins, cheese, _ = _coins_cap(m)
        if int(m.get("hp", 100)) > RECALL_HP or cheese > 0 or coins > 1:
            return False
        pos = _pt(m.get("position"))
        if pos is None or in_inner_zone(pos, memory):
            return False
        est = est_turns_to_exit(m, memory)
        if est < RECALL_MIN_TURNS:
            return False  # близко: дойдёт сам (и донесёт монету)
    # Свежему отряду нужно: респавн + путь от края до центра + запас. Иначе отзыв — чистый штраф.
    fresh_est = int(math.ceil(map_radius(memory) * TORTUOSITY / 5.0))
    return turns_left(turn_no) >= RESPAWN_DELAY + fresh_est + 30


def must_evacuate(mouse: dict[str, Any], memory: Any, turn_no: int) -> bool | None:
    """Решение об эвакуации мыши или None (legacy-триггеры)."""
    coins, _, cap = _coins_cap(mouse)
    if coins >= cap:
        return True
    pos = _pt(mouse.get("position"))
    if in_inner_zone(pos, memory):
        return True  # внутри среднего кольца — только к выходу (+1 за мышь даже без монет)
    est = est_turns_to_exit(mouse, memory)
    if _out_of_time(coins, est, turn_no):
        return True
    hp = int(mouse.get("hp", 100))
    return (
        (coins >= 3 and est <= EVAC_SHORT_TURNS)
        or (coins >= 2 and est <= EVAC_NEAR_TURNS)
        or (coins >= 1 and hp <= 45 and est <= EVAC_HURT_TURNS)
    )


def max_loot_detour(mouse: dict[str, Any], memory: Any, turn_no: int, must_evac: bool) -> int | None:
    """Максимальный крюк за лутом (в клетках Манхэттена, как max_loot_dist) или None.

    Бюджет в ходах T (туда-обратно, каждая остановка на луте съедает остаток хода):
    радиус = T * speed // 2.
    """
    coins, _, cap = _coins_cap(mouse)
    if coins >= cap:
        return 0
    speed = max(1, int(mouse.get("speed", 5) or 5))
    est = est_turns_to_exit(mouse, memory)
    if _out_of_time(coins, est, turn_no):
        return 0
    pos = _pt(mouse.get("position"))
    if must_evac or in_inner_zone(pos, memory):
        budget = 1
    elif coins == 0 and turns_left(turn_no) > 2 * est + 100:
        budget = 3
    else:
        budget = 2
    radius = budget * speed // 2
    # Сапоги ускоряют весь путь до центра на 40% — за ними до 2 ходов в одну сторону
    eq = mouse.get("equipment") if isinstance(mouse.get("equipment"), dict) else {}
    if pos is not None and int(eq.get("boots", 0) or 0) <= 0 and not must_evac:
        reach = 2 * speed
        for p, (kind, raw) in memory.equipment.items():
            if abs(p[0] - pos[0]) + abs(p[1] - pos[1]) > reach:
                continue
            if kind == "boots" or (kind == "bags" and int((raw or {}).get("boots", 0) or 0) > 0):
                radius = max(radius, reach)
                break
    return radius
