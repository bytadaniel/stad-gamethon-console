"""F. Навигация по полю расстояний (флаг FLAGS.field): роли, двери, пути. Заменяет колонну/поводок,
A* к выходу + кольцевой фронтир, TTL-замки целей, штрафы за след и пометки тупиков.

Роли (видны в memory.mouse_roles):
  EXPLORER — до MAX_EXPLORERS «расходных» мышей (< 2 монет, люк не убьёт): у каждой своя ДВЕРЬ.
  CARRIER  — эвакуируется (монеты / мало времени): по полю к выходу, сначала по безопасному слою.
  FOLLOWER — остальные: к клетке безопасного слоя с наименьшим D. Поводка нет, разведчиков не держат.
  SOLO     — ведомый, которому слой дальше дороги не даёт, а разведчика впереди рядом нет: сам вниз
             по D (риск режет hp_policy.unverified_budget).

Дверь — кусок фронтира (соседние известные клетки с туманом рядом, до DOOR_MAX штук), достижимый по
известным клеткам. Цена двери для мыши = путь до неё + D через её туман; сравниваем «излишек» над
D(мыши) (0 = дверь лежит на кратчайшем оптимистичном пути) + доля пути (ближние раньше).
Жадное назначение (Burgard): лучшая пара (мышь, дверь), дверь занята, соседние двери дорожают на
SEP_PEN, повтор. Гистерезис: у прежней двери излишек x KEEP_MULT, т.е. новая должна быть
заметно лучше; исчезла (исследована) — переназначение сразу. Двери кончились — мышь спускается по D.

Рельса шара, которую нельзя переждать (plan.toll), уже оценена в D. avoid всегда приходит вместе с ней.
Мышь, которую удар не убьёт, при спуске и по дороге к двери эти клетки проходит; остальным (plan.barred)
D через рельсу не годится: они идут в объезд (_around), а если его нет — за сыром или к фронтиру.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from heapq import heappop, heappush
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from . import balls, column, goals, home, rails
    from .field import BALL_TOLL, INF, FOG, DistField, get as get_field
except ImportError:  # pragma: no cover
    import balls  # type: ignore[no-redef]
    import column  # type: ignore[no-redef]
    import goals  # type: ignore[no-redef]
    import home  # type: ignore[no-redef]
    import rails  # type: ignore[no-redef]
    from field import BALL_TOLL, INF, FOG, DistField, get as get_field  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

EXPLORER = "EXPLORER"
FOLLOWER = "FOLLOWER"
CARRIER = "CARRIER"
SOLO = "SOLO"

MAX_EXPLORERS = 3
REACH_CAP = 2500        # клеток BFS от разведчика (двери ищем среди достигнутых)
ASTAR_CAP = 2500        # раскрытий A* к назначенной двери
LOCAL_CAP = 300         # раскрытий локального поиска «вниз по D»
DOOR_MAX = 12           # длинный фронтир комнаты режется на двери не больше стольких клеток
DOOR_MATCH = 8          # прежняя дверь = ближайшая в стольких клетках (манхэттен) от прежней цели
KEEP_MULT = 0.8         # гистерезис излишка прежней двери
KEEP_ABS = 20           # ... и ещё 2 клетки
SEP_DIST = 8            # двери ближе стольких клеток — «та же ветка»
SEP_PEN = 200           # штраф за вторую мышь в ту же ветку (20 клеток)
BACK_PEN = 300          # туман за дверью сам ведёт назад через неё: дверь в сторону от выхода
MAX_EXCESS = 1200       # дальше стольких (120 клеток) лишних клеток дверь не берём
PATH_DIV = 4            # доля длины пути в цене двери
FOLLOW_NEAR = 20        # разведчик впереди в стольких клетках: ведомый может его подождать
PATIENCE = 3            # ... не дольше стольких ходов стоя
WALK = 8.0              # цена клетки пути по слою при выборе цели (D одной клетки = 10): крюк до 25%
WALK_WEAK = 3.0         # ... для мыши, которую убьёт следующий люк
FALLBACK_EXPLORERS = 2  # у всех груз: столько здоровых с наименьшим грузом (< FALLBACK_COINS) разведывают
FALLBACK_COINS = 5
HOLD_ALT = 400          # другая дверь не хуже лучшей на 40 клеток: развилка не решена, ведомые ждут на ней
PROVEN = 60             # ... пока дверь разведчика не ушла за развилку на столько клеток пути
LOADED = 3              # с стольких монет мышь осторожнее: PROVEN x2, HOLD_ALT x3
HOLD_TURNS = 40         # ... и не дольше стольких ходов стоя
TURN_COST = 2           # цена поворота (0.2 клетки): при равенстве — прямо
AROUND_CAP = 8000       # раскрытий A* объезда рельсы (~30 мс, результат запоминается)
SHUT_PEN = 3000         # клетка, откуда D ведёт в закрытую для мыши рельсу, хуже на 300 клеток. Штраф, а не запрет:
#                         порядок клеток не зависит от того, где мышь стоит, и она не ходит между двумя
AROUND_NEAR = 20        # объезд не нашли: к рельсе ближе стольких клеток не подходим, ищем сыр/фронтир
PROGRESS = 5            # локальный поиск: D + путь * (PROGRESS-1)/PROGRESS — дальше лучше


@dataclass
class Door:
    cells: List[int]
    value: Dict[int, int]   # клетка -> D через её туман


@dataclass
class FieldPlan:
    roles: Dict[str, str] = dc_field(default_factory=dict)
    pos: Dict[str, Vec2] = dc_field(default_factory=dict)
    reach: Dict[str, Dict[int, int]] = dc_field(default_factory=dict)  # разведчик -> {клетка: шагов}
    door: Dict[str, Vec2] = dc_field(default_factory=dict)             # разведчик -> клетка двери
    doors: List[Door] = dc_field(default_factory=list)
    toll: Set[Vec2] = dc_field(default_factory=set)    # клетки, где шар бьёт каждый ход
    barred: Set[str] = dc_field(default_factory=set)   # мыши, которым через toll нельзя
    closed: Dict[str, Set[Vec2]] = dc_field(default_factory=dict)  # рельсы, которые мышь не смогла пройти (rails.py)
    hurry: Set[str] = dc_field(default_factory=set)  # ждать на развилке нельзя: дорога известна / мало времени

    def shut(self, mid: str) -> Set[Vec2]:
        """Клетки рельс, закрытые для этой мыши: D через них ей не годится."""
        own = self.closed.get(mid, set())
        return own | self.toll if mid in self.barred else own

    @property
    def explorers(self) -> List[str]:
        return [m for m, r in self.roles.items() if r == EXPLORER]


def _reach(fld: DistField, start: int, avoid: Set[int], cap: int, toll: Set[int] = frozenset()) -> Dict[int, int]:
    """BFS по известным проходимым клеткам: {индекс: шагов}. Клетка toll стоит BALL_TOLL (тогда Дейкстра)."""
    known, w, W = fld.known, fld.w, fld.W
    if toll:
        out: Dict[int, int] = {}
        best = {start: 0}
        heap = [(0, start)]
        while heap and len(out) < cap:
            d, i = heappop(heap)
            if i in out:
                continue
            out[i] = d
            for n in (i + 1, i - 1, i + W, i - W):
                if known[n] and n not in out and w[n] < INF and n not in avoid:
                    nd = d + 1 + (BALL_TOLL // 10 if n in toll else 0)
                    if nd < best.get(n, INF):
                        best[n] = nd
                        heappush(heap, (nd, n))
        return out
    dist = {start: 0}
    q = [start]
    for i in q:  # список растёт по ходу обхода
        if len(dist) >= cap:
            break
        d = dist[i] + 1
        for n in (i + 1, i - 1, i + W, i - W):
            if known[n] and n not in dist and w[n] < INF and n not in avoid:
                dist[n] = d
                q.append(n)
    return dist


def _route(fld: DistField, start: int, avoid: Set[int], cap: int) -> Dict[int, int]:
    """Как _reach, но {клетка: откуда пришли}; порядок вставки = порядок BFS."""
    known, w, W = fld.known, fld.w, fld.W
    came = {start: start}
    q = [start]
    for i in q:
        if len(came) >= cap:
            break
        for n in (i + 1, i - 1, i + W, i - W):
            if known[n] and n not in came and w[n] < INF and n not in avoid:
                came[n] = i
                q.append(n)
    return came


def _hold(
    plan: FieldPlan, mid: str, fld: DistField, layer: Set[Vec2], avoid: Set[int], loaded: bool
) -> Optional[List[Vec2]]:
    """Путь до развилки, где ещё не ясно, чья дверь верная ([] — мы на ней); None — ждать нечего.

    Идём к лучшей двери (путь + D) только до места, где от дороги к ней отходит дорога к другой двери
    не хуже HOLD_ALT. В ветку, которую разведчик ещё не прошёл на PROVEN клеток, груз не заходит
    (живой test-25: весь отряд с 17 монетами ~160 ходов прочёсывал карман за разведчиком)."""
    # Чьи двери решают развилку: разведчик рядом, иначе ждём неизвестно кого
    pos = plan.pos[mid]
    busy = [fld.idx(d) for e, d in plan.door.items() if column._manhattan(plan.pos[e], pos) <= PROVEN]
    if not busy:
        return None
    came = _route(fld, fld.idx(pos), avoid, REACH_CAP)

    def path(i: int) -> List[int]:
        out = [i]
        while came[i] != i:
            i = came[i]
            out.append(i)
        return out[::-1]

    proven = PROVEN * 2 if loaded else PROVEN
    worst = HOLD_ALT * 3 if loaded else HOLD_ALT
    ways: List[Tuple[int, int, List[int]]] = []
    for door in plan.doors:
        near = [i for i in door.cells if i in came]
        if near:
            i = min(near, key=lambda c: (door.value[c], c))
            p = path(i)
            ways.append((10 * len(p) + door.value[i], i, p))
    if len(ways) < 2:
        return None
    ways.sort(key=lambda way: way[:2])
    cost, lead, main = ways[0]
    if not any(_man(fld, i, d) <= DOOR_MAX for c, i, _ in ways if c <= cost + worst for d in busy):
        return None
    stop = None
    for c2, i2, alt in ways[1:]:
        if c2 > cost + worst:
            break
        if _man(fld, lead, i2) <= SEP_DIST:
            continue
        n = 0  # коридоры шириной 2: «та же дорога» — рядом, а не клетка в клетку
        while n < len(main) and n < len(alt) and _man(fld, main[n], alt[n]) <= 2:
            n += 1
        if len(main) - n < proven and (stop is None or n < stop):
            stop = n
    if stop is None:
        return None
    out: List[Vec2] = []
    for i in main[1:stop]:
        c = fld.cell(i)
        if c not in layer:
            break
        out.append(c)
    return out


def find_doors(fld: DistField, reached: Iterable[int]) -> List[Door]:
    """Кластеры (8-связность, до DOOR_MAX клеток) достигнутых клеток фронтира."""
    g, w, W, known = fld.g, fld.w, fld.W, fld.known
    value: Dict[int, int] = {}
    for i in reached:
        best = INF
        for n in (i + 1, i - 1, i + W, i - W):
            if not known[n] and w[n] < INF and g[n] < INF:
                v = g[n] + w[n]
                if g[n] >= g[i] + w[i]:
                    v += BACK_PEN
                if v < best:
                    best = v
        if best < INF:
            value[i] = best
    doors: List[Door] = []
    left = set(value)
    for seed in sorted(value):
        if seed not in left:
            continue
        left.discard(seed)
        comp = [seed]
        for i in comp:
            if len(comp) >= DOOR_MAX:
                break
            for n in (i + 1, i - 1, i + W, i - W, i + W + 1, i + W - 1, i - W + 1, i - W - 1):
                if n in left and len(comp) < DOOR_MAX:
                    left.discard(n)
                    comp.append(n)
        doors.append(Door(comp, {i: value[i] for i in comp}))
    return doors


def _man(fld: DistField, a: int, b: int) -> int:
    W = fld.W
    return abs(a % W - b % W) + abs(a // W - b // W)


def assign_doors(
    fld: DistField, explorers: Dict[str, int], reach: Dict[str, Dict[int, int]], doors: List[Door], prev: Dict[str, int]
) -> Dict[str, int]:
    """Жадно раздаёт двери: {мышь: клетка двери}. prev — прошлые цели (гистерезис)."""
    opts: List[Tuple[float, str, int, int]] = []  # (цена, мышь, номер двери, клетка)
    for mid, pos in explorers.items():
        r = reach[mid]
        here = fld.at(fld.cell(pos))
        mine: List[Tuple[float, int, int]] = []
        keep: Optional[Tuple[int, int]] = None  # (расстояние до прежней цели, номер)
        for k, door in enumerate(doors):
            cand = [(10 * r[i] + v, i) for i, v in door.value.items() if i in r]
            if not cand:
                continue
            total, cell = min(cand)
            mine.append((max(0, total - here) if here < INF else total, k, cell))
            if mid in prev:
                d = min(_man(fld, i, prev[mid]) for i in door.cells)
                if d <= DOOR_MATCH and (keep is None or d < keep[0]):
                    keep = (d, k)
        for excess, k, cell in mine:
            if here < INF and excess > MAX_EXCESS:
                continue
            cost = excess + 10 * r[cell] / PATH_DIV
            if keep is not None and keep[1] == k:
                cost = cost * KEEP_MULT - KEEP_ABS
            opts.append((cost, mid, k, cell))
    out: Dict[str, int] = {}
    taken: Set[int] = set()
    while opts:
        _, mid, k, cell = min(opts)
        out[mid] = cell
        taken.add(k)
        nxt = []
        for cost, m2, k2, c2 in opts:
            if m2 == mid or k2 in taken:
                continue
            nxt.append((cost + (SEP_PEN if _man(fld, cell, c2) <= SEP_DIST else 0), m2, k2, c2))
        opts = nxt
    return out


def plan_turn(
    mice: List[Dict[str, Any]], memory: Any, evacuating: Set[str], avoid: Set[Vec2],
    toll: Iterable[Vec2] = (),
) -> Optional[FieldPlan]:
    """Роли и двери на ход."""
    fld = get_field(memory)
    if fld is None:
        return None
    plan = FieldPlan(toll=set(toll))
    by_id: Dict[str, Dict[str, Any]] = {}
    for m in mice:
        mid, p = str(m.get("id", "")), column._pt(m.get("position"))
        if mid and p is not None and fld.inb(p):
            by_id[mid] = m
            plan.pos[mid] = p
            if balls.heal_to_cross(column._hp(m), column._pocket(m)[1]) is None:
                plan.barred.add(mid)
    plan.closed = rails.closed_cells(memory)
    st = getattr(memory, "f_nav", None)
    if not isinstance(st, dict) or st["key"] != (memory.round_id, memory.generation):
        st = {"key": (memory.round_id, memory.generation), "explorers": [], "door": {}}
        memory.f_nav = st

    routed = {mid for mid, p in plan.pos.items() if goals.on_exit_route(memory, p)}  # дорога к выходу известна
    routed |= home.choose(memory, by_id, plan.pos, {mid: plan.shut(mid) for mid in by_id})
    # В зоне эвакуации (у центра) мышь без груза всё ещё разведчик: разведка там и есть путь к выходу
    ok = [mid for mid, m in by_id.items() if column.can_scout(m)]
    ok.sort(key=lambda mid: (mid not in st["explorers"], column._scout_key(by_id[mid], memory.exit_pos)))
    # Знающие дорогу места разведчиков не занимают: дверь им не нужна, идут вниз по D к выходу
    explorers = [mid for mid in ok if mid not in routed][:MAX_EXPLORERS] + [mid for mid in ok if mid in routed]
    if not explorers:  # все ранены/с грузом: до двух здоровых с наименьшим грузом, иначе одна любая
        rest = [mid for mid in by_id if mid not in evacuating]

        def load(mid: str) -> Tuple[Any, ...]:  # липкость стоит одну монету: полный мешок роль снимает
            m = by_id[mid]
            return (column.is_retreat(m), column._pocket(m)[0] - (mid in st["explorers"]), -column._hp(m), mid)

        rest.sort(key=load)
        fit = [m for m in rest if not column.is_retreat(by_id[m]) and column._pocket(by_id[m])[0] < FALLBACK_COINS]
        explorers = fit[:FALLBACK_EXPLORERS if len(by_id) > FALLBACK_EXPLORERS else 1] or rest[:1]
    for mid in by_id:
        plan.roles[mid] = EXPLORER if mid in explorers else CARRIER if mid in evacuating else FOLLOWER
    st["explorers"] = explorers
    plan.hurry = {
        mid for mid, m in by_id.items()
        if mid in routed or goals._out_of_time(column._pocket(m)[0], goals.est_turns_to_exit(m, memory), fld.turn)
    }

    av = _avoid(fld, avoid)
    hot = _avoid(fld, plan.toll)
    seekers: Dict[str, int] = {}
    reached: Set[int] = set()
    for mid in explorers:
        i = fld.idx(plan.pos[mid])
        shut = _avoid(fld, plan.shut(mid))
        if mid in plan.barred or not hot:
            plan.reach[mid] = _reach(fld, i, av | shut, REACH_CAP)
        else:
            plan.reach[mid] = _reach(fld, i, (av - hot) | shut, REACH_CAP, hot)
        if mid not in routed:
            seekers[mid] = i
            reached.update(plan.reach[mid])
    fr = {fld.idx(c) for c in fld.frontier if fld.inb(c)} & reached
    doors = plan.doors = find_doors(fld, fr)
    prev = {mid: fld.idx(c) for mid, c in st["door"].items() if mid in seekers}
    got = assign_doors(fld, seekers, plan.reach, doors, prev)
    plan.door = {mid: fld.cell(i) for mid, i in got.items()}
    st["door"] = plan.door
    return plan


def order(plan: FieldPlan, mice: List[Dict[str, Any]], memory: Any) -> List[Dict[str, Any]]:
    """Разведчики, эвакуанты, ведомые; внутри — ближние к выходу (по D) первыми: передние освобождают путь."""
    fld = get_field(memory)
    rank = {EXPLORER: 0, CARRIER: 1}

    def key(m: Dict[str, Any]) -> Tuple[int, int, str]:
        mid = str(m.get("id", ""))
        p = plan.pos.get(mid)
        return (rank.get(plan.roles.get(mid, ""), 2), fld.at(p) if fld and p else INF, mid)

    return sorted(mice, key=key)


def pioneers_ahead(plan: FieldPlan, mid: str, memory: Any) -> Set[str]:
    """Разведчики рядом и ближе к выходу: их есть смысл подождать, слой они растят перед нами."""
    fld = get_field(memory)
    pos = plan.pos.get(mid)
    if fld is None or pos is None:
        return set()
    here = fld.at(pos)
    return {
        e for e in plan.explorers
        if e != mid and fld.at(plan.pos[e]) <= here and column._manhattan(plan.pos[e], pos) <= FOLLOW_NEAR
    }


def loot_steps(plan: Optional[FieldPlan], mid: str, cell: Vec2, memory: Any) -> Optional[int]:
    """Шагов разведчика до лута по известным клеткам; None — не достижим (за стеной/далеко)."""
    fld = get_field(memory)
    if plan is None or fld is None or mid not in plan.reach or not fld.inb(cell):
        return None
    return plan.reach[mid].get(fld.idx(cell))


# ---------------------------------------------------------------- пути
def _heading(mouse: Dict[str, Any], W: int) -> int:
    return {"up": -W, "down": W, "left": -1, "right": 1}.get(str(mouse.get("facing", "")).lower(), 0)


def _unwind(parent: Dict[int, int], i: int, fld: DistField) -> List[Vec2]:
    out = []
    while i in parent:
        out.append(fld.cell(i))
        i = parent[i]
    out.reverse()
    return out


def _search(
    fld: DistField, start: int, heading: int, avoid: Set[int], pens: Dict[Vec2, float], goal: Optional[int], cap: int,
    dare: bool = True, shut: Set[int] = frozenset(),
) -> Tuple[Dict[int, int], int]:
    """goal задан — A* по известным клеткам до goal; иначе Дейкстра (и по туману) к лучшей клетке
    D + 0.8 * путь (штрафы выбирают дорогу, но не
    отбивают охоту идти; dare=False — за клетки со штрафом >= DANGER_PEN не заходим). Возвращает (родители, лучшая клетка; start — не нашлось)."""
    g, w, W, known, x0, y0 = fld.g, fld.w, fld.W, fld.known, fld.x0, fld.y0
    parent: Dict[int, int] = {}
    came = {start: heading}
    dist = {start: 0}
    base = {start: 0}  # путь без штрафов
    done: Set[int] = set()
    heap: List[Tuple[int, int]] = [(0, start)]
    memo: Dict[int, int] = {}

    def rated(i: int) -> int:
        return (g[i] + (SHUT_PEN if shut and _rail_ahead(fld, i, shut, memo) else 0)) * PROGRESS

    best, best_score = start, rated(start) if g[start] < INF else INF * PROGRESS
    while heap and len(done) < cap:
        _, i = heappop(heap)
        if i in done:
            continue
        done.add(i)
        d = dist[i]
        if goal is not None:
            if i == goal:
                return parent, i
        elif g[i] < INF:
            score = rated(i) + base[i] * (PROGRESS - 1)
            if score < best_score:
                best, best_score = i, score
        for s in (1, -1, W, -W):
            n = i + s
            wn = w[n]
            if wn >= INF or n in avoid or n in done or (goal is not None and not known[n]):
                continue
            step = wn + (0 if s == came[i] else TURN_COST)
            pen = pens.get((n % W + x0, n // W + y0), 0.0) if pens else 0.0
            if pen >= column.DANGER_PEN and not dare:
                continue
            nd = d + step + int(10 * pen)
            if nd < dist.get(n, INF):
                dist[n] = nd
                base[n] = base[i] + step
                parent[n] = i
                came[n] = s
                heappush(heap, (nd + (10 * _man(fld, n, goal) if goal is not None else 0), n))
    return parent, best if goal is None else start


def _avoid(fld: DistField, avoid: Set[Vec2]) -> Set[int]:
    return {fld.idx(c) for c in avoid if fld.inb(c)}


def descend(
    mouse: Dict[str, Any], pos: Vec2, memory: Any, avoid: Set[Vec2], penalties: Dict[Vec2, float],
    shut: Set[Vec2] = frozenset(),
) -> Optional[List[Vec2]]:
    """Путь вниз по D (туман разрешён). [] — сейчас лучше стоять; None — поля нет / закрытый карман.
    shut — закрытые рельсы: клетки, откуда D ведёт в них, хуже прочих (SHUT_PEN)."""
    fld = home.field_for(memory, str(mouse.get("id", "")))
    if fld is None or fld.at(pos) >= INF:
        return None
    av = _avoid(fld, avoid)
    # Опасные клетки (рельса шара) пережидаем, но не дольше PATIENCE ходов
    waited = int(memory.stuck_turns.get(str(mouse.get("id", "")), 0))
    dare = waited >= PATIENCE or penalties.get(pos, 0.0) >= column.DANGER_PEN
    start = fld.idx(pos)
    parent, best = _search(fld, start, _heading(mouse, fld.W), av, penalties, None, LOCAL_CAP, dare, _avoid(fld, shut))
    return _unwind(parent, best, fld)


def _next(fld: DistField, i: int) -> int:
    """Сосед, через которого D клетки i ведёт к выходу."""
    return fld.next(i)


def _rail_ahead(fld: DistField, start: int, toll: Set[int], memo: Dict[int, int]) -> int:
    """Куда спуск по D от start упирается: число шагов до клетки toll; 0 — до выхода (или до края
    домена поля) её нет; INF — поле ещё пересчитывается."""
    g = fld.g
    way = []
    i = start
    res = 0
    while i not in fld.exit_idx:
        if i in memo:
            res = memo[i]
            break
        way.append(i)
        n = _next(fld, i)
        if n in toll:
            memo[i] = res = 1
            way.pop()
            break
        # Шаг не вниз — волна ещё идёт. Прощаем только первый (мышь на сработавшем люке): иначе обход зациклится
        if g[n] >= g[i] and (i != start or len(way) > 1):
            # Вне домена D заморожено: спуск упёрся в его край, а не в волну. Дальше туман, рельс там не знаем
            res = INF if fld.dom[i] else 0
            break
        i = n
    for i in reversed(way):
        res = min(INF, res + 1) if res else 0
        memo[i] = res
    return res


def _around(plan: FieldPlan, mouse: Dict[str, Any], memory: Any, avoid: Set[Vec2]) -> Optional[List[Vec2]]:
    """Путь мыши, которой через рельсу нельзя, а D ведёт через неё. None — рельса не мешает / идти некуда.

    A* с эвристикой D (цены только растут — она точная снизу): первая клетка, спуск от которой рельсы не
    касается, — оптимальный объезд. Путь держим до конца: иначе поле тут же повернёт мышь обратно.
    Объезда нет (карман за рельсой) — ближайший сыр, затем фронтир."""
    fld = get_field(memory)
    mid = str(mouse.get("id", ""))
    shut = plan.shut(mid)
    if fld is None or not shut:
        return None
    pos = plan.pos[mid]
    av = _avoid(fld, avoid | shut)
    ways: Dict[str, List[Vec2]] = memory.f_nav.setdefault("around", {})
    been: Set[Vec2] = memory.f_nav.setdefault("been", set())  # фронтир, куда уже ходили: второй раз нового не увидим
    been.add(pos)
    old = ways.pop(mid, [])
    if pos in old[:-1]:
        rest = old[old.index(pos) + 1:]
        # Рельсу сняли — D больше не растёт через неё, путь бросаем (первая клетка записи — рельса)
        if old[0] in shut and all(fld.cost(c) < INF and fld.idx(c) not in av for c in rest):
            ways[mid] = old
            return rest
    toll, start, g, w, W = _avoid(fld, shut), fld.idx(pos), fld.g, fld.w, fld.W
    memo: Dict[int, int] = {}
    ahead = _rail_ahead(fld, start, toll, memo)
    if not ahead or ahead >= INF:
        return None
    rail = start
    for _ in range(ahead):
        rail = _next(fld, rail)
    parent: Dict[int, int] = {}
    dist = {start: 0}
    done: Set[int] = set()
    heap = [(g[start], start)]
    goal = None
    while heap and len(done) < AROUND_CAP:
        _, i = heappop(heap)
        if i in done:
            continue
        done.add(i)
        if i != start and not _rail_ahead(fld, i, toll, memo):
            goal = i
            break
        for n in (i + 1, i - 1, i + W, i - W):
            if w[n] >= INF or g[n] >= INF or n in av or n in done:
                continue
            nd = dist[i] + w[n]
            if nd < dist.get(n, INF):
                dist[n] = nd
                parent[n] = i
                heappush(heap, (nd + g[n], n))
    if goal is None and ahead <= AROUND_NEAR:
        parent = _route(fld, start, av, AROUND_CAP)
        del parent[start]
        cheese = {fld.idx(c) for c in memory.cheese if fld.inb(c)}
        edge = {fld.idx(c) for c in fld.frontier - been}
        goal = next((i for i in parent if i in cheese), None) or next((i for i in parent if i in edge), None)
    if goal is None:
        return None
    path = _unwind(parent, goal, fld)
    ways[mid] = [fld.cell(rail), pos, *path]
    return path


def _too_thick(path: List[Vec2], toll: Set[Vec2], speed: int) -> bool:
    """Вдоль рельсы за один ход не пройти: ход кончился бы на ней, шар ударил бы дважды."""
    k = next((k for k, c in enumerate(path) if c in toll), None)
    if k is None:
        return False
    n = 0
    while k + n < len(path) and path[k + n] in toll:
        n += 1
    return n + 1 > speed


def _down(
    plan: FieldPlan, mouse: Dict[str, Any], memory: Any, avoid: Set[Vec2], penalties: Dict[Vec2, float]
) -> Optional[List[Vec2]]:
    """descend() с учётом рельсы: насквозь, если удар не убьёт, иначе в объезд."""
    mid = str(mouse.get("id", ""))
    shut = plan.shut(mid)
    if home.is_on(memory, mid):  # известная дорога: закрытая рельса ещё далеко (home.RAIL_NEAR), объезд не ищем
        barred = mid in plan.barred
        path = descend(mouse, plan.pos[mid], memory, avoid | shut if barred else (avoid - plan.toll) | shut, penalties)
        if path and not (not barred and _too_thick(path, plan.toll, int(mouse.get("speed", 5)))):
            return path
    if mid not in plan.barred:
        way = _around(plan, mouse, memory, avoid - plan.toll) if shut else None
        path = way or descend(mouse, plan.pos[mid], memory, (avoid - plan.toll) | shut, penalties, shut)
        if not path or not _too_thick(path, plan.toll, int(mouse.get("speed", 5))):
            return path
        plan.barred.add(mid)
        shut = plan.shut(mid)
    way = _around(plan, mouse, memory, avoid)
    return way or descend(mouse, plan.pos[mid], memory, avoid | shut, penalties, shut)


def explorer_path(
    plan: FieldPlan, mouse: Dict[str, Any], memory: Any, avoid: Set[Vec2], penalties: Dict[Vec2, float], speed: int
) -> Optional[List[Vec2]]:
    """К своей двери по известным клеткам и дальше в её туман вниз по D; без двери — descend()."""
    mid = str(mouse.get("id", ""))
    pos, door = plan.pos[mid], plan.door.get(mid)
    if door is None:
        return _down(plan, mouse, memory, avoid, penalties)
    fld = get_field(memory)
    assert fld is not None
    av = _avoid(fld, (avoid if mid in plan.barred else avoid - plan.toll) | plan.shut(mid))
    start, goal = fld.idx(pos), fld.idx(door)
    path: List[Vec2] = []
    if start != goal:
        parent, end = _search(fld, start, _heading(mouse, fld.W), av, penalties, goal, ASTAR_CAP)
        if end != goal:
            return _down(plan, mouse, memory, avoid, penalties)
        path = _unwind(parent, goal, fld)
        if _too_thick(path, plan.toll, speed):
            plan.barred.add(mid)
            return _down(plan, mouse, memory, avoid, penalties)
    g, w, W, known = fld.g, fld.w, fld.W, fld.known
    cur = goal
    prev = fld.idx(path[-2]) if len(path) > 1 else start
    head = goal - prev if path else _heading(mouse, W)
    seen = {start, goal}
    while len(path) < speed:
        nxt = [
            (g[n] + w[n] + (0 if n - cur == head else TURN_COST), n)
            for n in (cur + 1, cur - 1, cur + W, cur - W)
            if n not in seen and not known[n] and w[n] < INF and g[n] < INF and n not in av
        ]
        if not nxt:
            break
        n = min(nxt)[1]
        seen.add(n)
        head, cur = n - cur, n
        path.append(fld.cell(n))
    return path


def follower_path(
    plan: FieldPlan, mouse: Dict[str, Any], memory: Any, avoid: Set[Vec2], penalties: Dict[Vec2, float],
    claimed: Set[Vec2], must_evacuate: bool,
) -> Optional[List[Vec2]]:
    """Ведомый/эвакуант: лут у слоя -> клетка слоя с наименьшим D -> (слой кончился) сам вниз по D.
    Меняет метку FOLLOWER -> SOLO, если уходит со слоя. None — закрытый карман (решает планировщик)."""
    mid = str(mouse.get("id", ""))
    fld = home.field_for(memory, mid)
    at_home = home.is_on(memory, mid)
    pos = plan.pos.get(mid)
    if fld is None or pos is None:
        return None
    layer = column.safe_layer(memory)
    own = set(plan.pos.values())
    shut = plan.shut(mid)
    avoid = avoid | shut
    lay = column.layer_search(pos, layer, own, memory, avoid, penalties)
    loot = column.layer_loot(mouse, pos, lay, memory, avoid, penalties, claimed, must_evacuate, False)
    if loot is not None:
        return loot
    way = _around(plan, mouse, memory, avoid) if shut and not at_home else None
    if way:
        if plan.roles[mid] == FOLLOWER:
            plan.roles[mid] = SOLO
        return way
    waiting = int(memory.stuck_turns.get(mid, 0))
    if plan.doors and mid not in plan.hurry and mid not in plan.explorers and waiting < HOLD_TURNS:
        loaded = column._pocket(mouse)[0] >= LOADED
        stay = _hold(plan, mid, fld, layer, _avoid(fld, avoid), loaded)
        if stay is not None and (stay or penalties.get(pos, 0.0) < column.DANGER_PEN):
            return stay
    here = fld.at(pos)
    danger = penalties.get(pos, 0.0) >= column.DANGER_PEN
    # Лучшая клетка слоя: min D + walk * путь (своя клетка — путь 0). Такой выбор не качается: шаг к
    # цели удешевляет её и удорожает остальные. Раненому (люк убьёт) крюк по слою вчетверо дешевле.
    walk = WALK_WEAK if column.is_retreat(mouse) else WALK
    off, memo = _avoid(fld, shut) if not at_home else set(), {}
    best = min(
        (c for c in lay.done if fld.val(c) < INF),
        key=lambda c: (fld.val(c) + (SHUT_PEN if off and _rail_ahead(fld, fld.idx(c), off, memo) else 0) + walk * lay.steps[c] + 10 * penalties.get(c, 0.0), lay.steps[c]),
        default=pos,
    )
    if best != pos:
        return lay.path_to(best)
    if here >= INF:
        return None
    if pioneers_ahead(plan, mid, memory) and waiting < PATIENCE and not danger:
        return []
    if plan.roles[mid] == FOLLOWER:
        plan.roles[mid] = SOLO
    return _down(plan, mouse, memory, avoid, penalties)
