"""Проход рельсы шара, у которой мышь застряла: план на несколько ходов вперёд.

Обычная навигация смотрит на один ход: клетка под шаром запрещена (hard) или дорога (soft). У рельсы без
удобного окна мышь из-за этого стоит до конца раунда или ходит взад-вперёд (раунд r20261212-055331: рельсы
длиной 6 и 10, 750 и 811 ходов). Здесь срок ожидания общий для рельс любой длины:

1. Нет прогресса — за STALL ходов мышь не ушла дальше STALL_R клеток, а спуск по D (или сама мышь) касается
   рельсы ближе NEAR шагов. Считаем по смещению в своём состоянии: шаг туда-обратно его не сбрасывает
   (в отличие от stuck_turns), а длинный объезд — это смещение, он не мешает.
2. Поиск по (ход, клетка) с прогнозом шара: сначала без единого удара (сколько нужно — ждём окна, до HORIZON
   ходов), при старом наблюдении — с запасом +-1 клетка, затем без запаса.
3. Окна нет — один удар на весь проход, если он не убьёт (при HP <= 75 сначала сыр). После удара фаза шара
   неизвестна, поэтому дальше все клетки рельс запрещены: второго удара план не допускает.
4. Плана нет — рельса закрывается для этой мыши (closed_cells), fieldnav ведёт её в объезд.

Режим прохода держится до цели: иначе, отойдя от рельсы, мышь вернулась бы к одноходовой навигации.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from . import balls, column, fieldnav, home
    from .field import INF, get as get_field
except ImportError:  # pragma: no cover
    import balls  # type: ignore[no-redef]
    import column  # type: ignore[no-redef]
    import fieldnav  # type: ignore[no-redef]
    import home  # type: ignore[no-redef]
    from field import INF, get as get_field  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

STALL = 8        # ходов без смещения — столько рельсу пережидает обычная навигация
STALL_R = 5      # «не ушла»: все позиции окна не дальше стольких клеток (шаг мыши — 5)
NEAR = 10        # рельса на спуске по D не дальше стольких шагов: держит именно она
HORIZON = 12     # ходов вперёд: у рельс длиной до 12 картина ударов за это время повторяется
RADIUS = 30      # клеток от мыши: граница поиска
GAIN = 100       # вдоль длинной рельсы цель — клетка вне рельс, где D меньше на 10 клеток
RETRY = 20       # закрытую рельсу пробуем снова через столько ходов без прогресса


@dataclass
class Crossing:
    path: List[Vec2]   # [] — стоять: ждать окна или лечиться
    heal: int
    rail: Vec2         # клетка рельсы впереди (смотреть туда)


@dataclass
class _State:
    key: Tuple[Any, ...]
    trail: Dict[str, deque] = dc_field(default_factory=dict)
    active: Dict[str, Tuple[int, int, bool, Vec2]] = dc_field(default_factory=dict)  # мышь -> (D в начале, крайний ход, поле home, рельса)
    closed: Dict[str, Tuple[Set[Vec2], bool]] = dc_field(default_factory=dict)  # мышь -> (рельса, могла ли пережить удар)
    failed: Dict[str, int] = dc_field(default_factory=dict)                 # мышь -> ход последней неудачи
    rails: List[balls.Rail] = dc_field(default_factory=list)


def on_update(memory: Any, positions: Dict[str, Vec2], rails: List[balls.Rail], turn: int) -> None:
    st = getattr(memory, "rail_state", None)
    key = (memory.round_id, memory.generation)
    if not isinstance(st, _State) or st.key != key:
        st = memory.rail_state = _State(key)
    st.rails = rails
    for mid, pos in positions.items():
        st.trail.setdefault(mid, deque(maxlen=STALL + 1)).append(pos)
    on_rail = set().union(*(r.cells for r in rails)) if rails else set()
    for mid in [m for m, (cells, _) in st.closed.items() if m not in positions or not cells <= on_rail]:
        del st.closed[mid]  # шара на этой рельсе больше нет (или рельса другая)


def closed_cells(memory: Any) -> Dict[str, Set[Vec2]]:
    st = getattr(memory, "rail_state", None)
    return {mid: cells for mid, (cells, _) in st.closed.items()} if isinstance(st, _State) else {}


def _stalled(trail: deque) -> bool:
    last = trail[-1]
    return len(trail) > STALL and all(column._manhattan(p, last) <= STALL_R for p in trail)


def crossing(
    mouse: Dict[str, Any], memory: Any, turn: int, taken: Set[Vec2], standing: Set[Vec2]
) -> Optional[Crossing]:
    """Ход по плану прохода; None — рельса ни при чём или плана нет (решает обычная навигация).

    taken — где в этот ход нельзя закончить, standing — кто точно не уйдёт (сквозь них не идём)."""
    st = getattr(memory, "rail_state", None)
    fld = home.field_for(memory, str(mouse.get("id", "")))
    mid, pos = str(mouse.get("id", "")), column._pt(mouse.get("position"))
    if not isinstance(st, _State) or fld is None or pos is None or not st.rails or mid not in st.trail:
        return None
    here = fld.at(pos)
    at_home = home.is_on(memory, mid)
    if mid in st.active and st.active[mid][2] != at_home:
        st.active[mid] = (here, st.active[mid][1], at_home, st.active[mid][3])  # мышь сменила поле: прежнее D с новым не сравнить
    hp, cheese = column._hp(mouse), column._pocket(mouse)[1]
    bites = balls.heal_to_cross(hp, cheese)
    if mid in st.closed and bites is not None and not st.closed[mid][1]:
        del st.closed[mid]  # нашла сыр: удар теперь не смертелен
        st.failed.pop(mid, None)
    if here >= INF or (mid not in st.active and (not _stalled(st.trail[mid]) or turn < st.failed.get(mid, -RETRY) + RETRY)):
        return None

    every = {fld.idx(c) for r in st.rails for c in r.cells if fld.inb(c)}
    ahead = fieldnav._rail_ahead(fld, fld.idx(pos), every, {})
    first = pos
    if pos not in {c for r in st.rails for c in r.cells}:
        begun = st.active.get(mid)
        if 0 < ahead <= NEAR:
            i = fld.idx(pos)
            for _ in range(ahead):
                i = fieldnav._next(fld, i)
            first = fld.cell(i)
        elif begun and here >= begun[0]:
            # Начатый проход не бросаем: план отводит мышь ждать окна туда, где рельса дальше NEAR или D ведёт уже
            # мимо неё, а обычная навигация вернула бы мышь назад — и так без конца. Время ограничено сроком until
            first = begun[3]
        else:
            st.active.pop(mid, None)
            return None
    block = set().union(*(r.cells for r in st.rails if first in r.cells))
    start_d, until, _, _ = st.active.setdefault(mid, (here, turn + 2 * HORIZON, at_home, first))
    found = None
    if turn <= until and not (first != pos and here <= start_d - GAIN):
        found = _plan(fld, pos, int(mouse.get("speed", 5)), st.rails, block, start_d, taken, standing,
                      set(memory.known_traps), bites is not None)
    elif turn <= until:
        st.active.pop(mid)  # цель прохода достигнута
        return None
    if found is None:
        st.active.pop(mid, None)
        st.failed[mid] = turn
        st.closed[mid] = (block, bites is not None)
        return None
    path, hit = found
    if hit and bites:
        return Crossing([], bites, first)
    return Crossing(path, 0, first)


def _plan(
    fld: Any, pos: Vec2, speed: int, rails: List[balls.Rail], block: Set[Vec2], start_d: int,
    taken: Set[Vec2], standing: Set[Vec2], traps: Set[Vec2], may_hit: bool,
) -> Optional[Tuple[List[Vec2], bool]]:
    """(путь этого хода, будет ли в плане удар) или None."""
    idx = fld.idx
    near = [r for r in rails if any(column._manhattan(c, pos) <= RADIUS + balls.SPEED for c in r.cells)]
    on_rail = {idx(c) for r in near for c in r.cells if fld.inb(c)}
    gate = {idx(c) for c in block if fld.inb(c)}
    ban = {idx(c) for c in traps if fld.inb(c)}
    memo: Dict[int, int] = {}

    def goal(i: int) -> bool:
        if i in on_rail or fld.g[i] >= start_d:
            return False
        return fld.g[i] <= start_d - GAIN or not fieldnav._rail_ahead(fld, i, gate, memo)

    start = idx(pos)
    room = _room(fld, start, on_rail, ban)
    if not any(goal(i) for i in room if i not in ban):
        return None  # цели нет и без шара: незачем трижды перебирать все ходы
    options = [(1, False), (0, False)] + ([(0, True)] if may_hit else [])
    if not any(r.line for r in near):
        options = options[1:]  # запас меняет прогноз только закрытых рельс
    for margin, hit in options:
        sweeps = [{idx(c) for r in near for c in r.sweep(k, margin) if fld.inb(c)} for k in range(HORIZON)]
        path = _search(room, start, speed, sweeps, on_rail, ban, {idx(c) for c in taken if fld.inb(c)},
                       {idx(c) for c in standing if fld.inb(c)}, goal, hit)
        if path is not None:
            return [fld.cell(i) for i in path], hit
    return None


def _room(fld: Any, start: int, on_rail: Set[int], ban: Set[int]) -> Dict[int, List[int]]:
    """Клетки в RADIUS, куда от start есть дорога, если шара нет: клетка -> соседи. Общее для всех ходов поиска."""
    w, W, known = fld.w, fld.W, fld.known
    px, py = start % W, start // W
    room: Dict[int, List[int]] = {start: []}
    queue = [start]
    for i in queue:
        for j in (i + 1, i - 1, i + W, i - W):
            if w[j] >= INF or j in ban or abs(j % W - px) + abs(j // W - py) > RADIUS:
                continue
            if not known[j] and (i in on_rail or j in on_rail):
                continue  # в тумане может быть стена: мышь остановится прямо на рельсе
            room[i].append(j)
            if j not in room:
                room[j] = []
                queue.append(j)
    return room


def _search(
    room: Dict[int, List[int]], start: int, speed: int, sweeps: List[Set[int]], on_rail: Set[int], ban: Set[int],
    taken: Set[int], standing: Set[int], goal: Any, may_hit: bool,
) -> Optional[List[int]]:
    """Слои по ходам. Состояние — (клетка, был ли удар). Возвращает путь первого хода кратчайшего по ходам плана."""
    layer: Dict[Tuple[int, bool], List[int]] = {(start, False): []}   # состояние -> путь первого хода
    for k, sweep in enumerate(sweeps):
        block = standing if k == 0 else frozenset()
        nxt: Dict[Tuple[int, bool], List[int]] = {}
        queue: List[Tuple[int, bool, bool, int]] = []
        came: Dict[Tuple[int, bool, bool], Any] = {}
        for (i, spent), way in layer.items():
            hit = i in sweep
            if hit and (spent or not may_hit):
                continue
            s = (i, spent, hit)
            came[s] = (None, way)
            queue.append((*s, 0))
        for i, spent, hit, n in queue:  # список растёт по ходу обхода (BFS внутри хода)
            s = (i, spent, hit)
            used = spent or hit
            # После удара фаза шара неизвестна: ход с ударом и все следующие кончаются вне рельс
            if i not in ban and not (k == 0 and i in taken) and not (used and i in on_rail) and (i, used) not in nxt:
                way = came[s][1]
                if k == 0:
                    way, t = [], s
                    while came[t][0] is not None:
                        way.append(t[0])
                        t = came[t][0]
                    way.reverse()
                nxt[(i, used)] = way
                if goal(i):
                    return way
            if n >= speed:
                continue
            for j in room[i]:
                if j in block or (spent and j in on_rail):
                    continue
                h = hit or j in sweep
                t = (j, spent, h)
                if (h and (spent or not may_hit)) or t in came:
                    continue
                came[t] = (s, came[s][1])
                queue.append((*t, n + 1))
        layer = nxt
    return None
