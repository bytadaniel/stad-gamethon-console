"""Известная дорога к найденному выходу.

Основное поле D (field.py) считает туман свободным: так выход ищут. Когда площадку уже видели, этот оптимизм
вреден (r20261212-124714, ходы 536-892: мышь с 5 монетами знала дорогу в 605 клеток, но искала новую через туман,
где прямая — 283). Поэтому рядом живёт второе поле H: Дейкстра от площадки по известным клеткам с ценами основного
поля; туман — только разрывами до GAP клеток (дорогу рвут телепорты) и по цене его настоящей длины.

Цена тумана — не константа: сколько ходов на клетку прямой ушло в этом раунде у мыши, нашедшей площадку (PACE).
Отношение кратчайшего известного пути к прямой (1,8-2,1) для этого мало: в него не входят тупики и возвраты.
Мышь переходит на H, когда ходов по нему меньше, чем через туман, и уходит, только если он хуже в KEEP раз.
Основное поле не трогаем. H строится порциями (POPS клеток за ход) и подменяется целиком.
"""

from __future__ import annotations

import copy
from heapq import heappop, heappush
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from . import field
except ImportError:  # pragma: no cover
    import field  # type: ignore[no-redef]

INF, VER, FOG, BALL_TOLL = field.INF, field.VER, field.FOG, field.BALL_TOLL

POPS = 2500         # клеток H за ход
EVERY = 5           # пауза между перестройками H, ходов
SPEED = 5
GAP = 40            # туман подряд: не хватает в среднем ~30 клеток
PACE = 0.9          # ходов на клетку прямой, если замера нет (замеры: 0.87 и 0.95)
PACE_LIM = (0.4, 2.0)
PACE_FROM = 100     # меряем, если мышь приблизилась хотя бы на столько клеток
BEYOND = 600        # H дальше самой дальней мыши на 60 клеток не нужно
KEEP = 1.3          # уходим с известной дороги, если туман быстрее во столько раз
RAIL_NEAR = 20      # рельса, которую мышь не переживёт, ближе стольких клеток: дальше ведёт обычная навигация


class Home:
    def __init__(self, round_id: str) -> None:
        self.round_id = round_id
        self.born: Dict[str, Tuple[int, int]] = {}   # мышь -> (ход, манхэттен до площадки) при появлении
        self.pace: Optional[float] = None
        self.ready: Optional[List[int]] = None   # готовое H
        self.view: Any = None                    # основное поле с подменённым D
        self.fld: Any = None                     # основное поле, по сетке которого построено H
        self.next_turn = 0
        self.job: Optional[Tuple[Any, ...]] = None
        self.on: Set[str] = set()                # мыши на известной дороге
        self.ban: Set[str] = set()               # упёрлись в смертельную рельсу: до лечения H не предлагаем

    def _start(self, fld: Any) -> None:
        g = [INF] * len(fld.g)
        heap = []
        for i in fld.exit_idx:
            g[i] = 0
            heap.append((0, i))
        self.job = (g, heap, {i: 0 for i in fld.exit_idx}, set(), int(VER * SPEED * (self.pace or PACE)))

    def _work(self, fld: Any, pops: int, mice: List[int]) -> bool:
        """Порция Дейкстры; True — H готово."""
        assert self.job is not None
        g, heap, run, done, fog = self.job
        w, known, W = fld.w, fld.known, fld.W
        limit = max(g[i] for i in mice) + BEYOND if mice and all(i in done for i in mice) else INF
        while heap and pops > 0 and heap[0][0] <= limit:
            d, i = heappop(heap)
            if i in done:
                continue
            done.add(i)
            pops -= 1
            wi = w[i]
            if wi >= INF:
                continue  # за время постройки здесь нашли стену или ловушку
            fogged = run[i] > 0
            nd = d + (wi - FOG + fog if fogged else wi)
            for n in (i + 1, i - 1, i + W, i - W):
                wn = w[n]
                if wn >= INF or nd >= g[n]:
                    continue
                # Пройденная клетка — пол, даже если её не увидели: в cells такие дыры есть
                r = 0 if known[n] or wn in (VER, VER + BALL_TOLL) else run[i] + 1
                if r > GAP:
                    continue
                g[n] = nd
                run[n] = r
                heappush(heap, (nd, n))
        if heap and heap[0][0] <= limit:
            return False
        self.ready, self.job = g, None
        return True


def _home(memory: Any) -> Optional[Home]:
    h = getattr(memory, "home", None)
    return h if h is not None and h.round_id == memory.round_id else None


def on_update(memory: Any, turn: int, pos: Dict[str, Any]) -> None:
    """После field.on_update: замер темпа и очередная порция H."""
    fld = field.get(memory)
    if fld is None:
        return
    h = _home(memory)
    if h is None:
        h = memory.home = Home(memory.round_id)
    cx, cy = fld.centre
    far = {mid: abs(p[0] - cx) + abs(p[1] - cy) for mid, p in pos.items()}
    for mid, d in far.items():
        h.born.setdefault(mid, (turn, d))
    if not any(fld.known[i] for i in fld.exit_idx):
        return  # площадку ещё не видели
    if h.pace is None:
        h.pace = PACE
        if far:
            mid = min(far, key=lambda k: far[k])
            t0, d0 = h.born[mid]
            if d0 - far[mid] >= PACE_FROM:
                h.pace = min(PACE_LIM[1], max(PACE_LIM[0], (turn - t0) / (d0 - far[mid])))
    if h.fld is not fld:  # основное поле пересоздали (другая сетка) — H начинаем заново
        h.fld, h.ready, h.view, h.job, h.next_turn = fld, None, None, None, 0
        h.on = set()  # H нет — по известной дороге не идёт никто (иначе is_on врёт, пока строится новое)
    if h.job is None and turn >= h.next_turn:
        h._start(fld)
    if h.job is not None and h._work(fld, POPS, [fld.idx(p) for p in pos.values() if fld.inb(p)]):
        h.next_turn = turn + EVERY
    if h.ready is not None:  # w и known основного поля меняются на месте — вид всегда свежий
        h.view = copy.copy(fld)
        h.view.g, h.view.lagging = h.ready, True


def _turns(fld: Any, start: int, speed: int, pace: float, shut: Set[int]) -> Tuple[float, Optional[int]]:
    """(ходов до площадки по спуску, через сколько клеток закрытая рельса). Спуск упёрся (волна основного поля ещё
    идёт) — остаток считаем туманом длиной D."""
    g, w, known, exits = fld.g, fld.w, fld.known, fld.exit_idx
    i, seen, rail = start, 0, None
    out = 0.0
    while i not in exits:
        n = fld.next(i)
        if w[n] >= INF or g[n] >= INF or (g[n] >= g[i] and seen > 1):
            return (out + g[i] / FOG * pace if g[i] < INF else float(INF)), rail
        seen += 1
        if rail is None and n in shut:
            rail = seen
        out += 1 / speed if known[n] or w[n] in (VER, VER + BALL_TOLL) else pace
        i = n
    return out, rail


def choose(memory: Any, mice: Dict[str, Dict[str, Any]], pos: Dict[str, Any], shut: Dict[str, Set[Any]]) -> Set[str]:
    """Кто в этот ход идёт по известной дороге. shut — рельсы, которые мышь не переживёт."""
    h, fld = _home(memory), field.get(memory)
    if h is None or h.view is None or fld is None:
        return set()
    on: Set[str] = set()
    for mid, m in mice.items():
        bad = {fld.idx(c) for c in shut.get(mid, ()) if fld.inb(c)}
        if not bad:
            h.ban.discard(mid)
        if mid in h.ban:
            continue
        i = fld.idx(pos[mid])
        speed = max(1, int(m.get("speed", 5) or 5))
        known, rail = _turns(h.view, i, speed, h.pace or PACE, bad)
        if known >= INF:
            continue
        if rail is not None and rail <= RAIL_NEAR:
            h.ban.add(mid)
            continue
        guess, _ = _turns(fld, i, speed, h.pace or PACE, set())
        if known <= guess * (KEEP if mid in h.on else 1.0):  # равны — это одна и та же дорога
            on.add(mid)
    h.on = on
    return on


def field_for(memory: Any, mid: str) -> Any:
    """Поле, по которому идёт мышь: H на известной дороге, иначе D."""
    h = _home(memory)
    return h.view if h is not None and mid in h.on and h.view is not None else field.get(memory)


def turns(memory: Any, mouse: Dict[str, Any]) -> int:
    """Ходов до площадки по известной дороге; 0 — мышь идёт не по ней."""
    mid, p = str(mouse.get("id", "")), mouse.get("position")
    if not is_on(memory, mid):
        return 0
    return field_for(memory, mid).at((int(p[0]), int(p[1]))) // (VER * max(1, int(mouse.get("speed", 5) or 5)))


def is_on(memory: Any, mid: str) -> bool:
    h = _home(memory)
    return h is not None and mid in h.on
