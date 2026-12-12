"""Поиск пути по клеткам с произвольной функцией стоимости.

Свой, а не из planner.py: сигнатуры там меняются параллельно, а нам нужна
стоимость клетки, зависящая от роли (безопасный слой / туман / рельсы).
"""

from __future__ import annotations

import heapq
from typing import Callable, Optional

Vec2 = tuple[int, int]
CostFn = Callable[[Vec2], Optional[float]]  # None = клетка непроходима

STEPS: tuple[Vec2, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def manhattan(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class SearchResult:
    def __init__(self, start: Vec2) -> None:
        self.start = start
        self.dist: dict[Vec2, float] = {start: 0.0}
        self.parent: dict[Vec2, Vec2] = {}
        self.best: Vec2 = start  # ближайшая к цели достигнутая клетка (для A*)

    def path_to(self, cell: Vec2) -> list[Vec2]:
        """Путь без стартовой клетки; [] если клетка не достигнута или это старт."""
        if cell not in self.dist or cell == self.start:
            return []
        out: list[Vec2] = []
        cur = cell
        while cur != self.start:
            out.append(cur)
            cur = self.parent[cur]
        out.reverse()
        return out


def search(
    start: Vec2,
    cost: CostFn,
    target: Vec2 | None = None,
    max_dist: float = float("inf"),
    max_expansions: int = 30000,
    weight: float = 1.0,
) -> SearchResult:
    """A* к target (если задан) или Дейкстра по всем клеткам в пределах max_dist.

    Стоимость входа в клетку = cost(cell) (>= 1). Стартовая клетка не оценивается.
    weight > 1 — взвешенный (жадный) A*: быстрее в тумане, путь чуть длиннее.
    """
    res = SearchResult(start)
    best_h = manhattan(start, target) if target is not None else 0
    heap: list[tuple[float, float, Vec2]] = [(float(best_h), 0.0, start)]
    expansions = 0
    while heap and expansions < max_expansions:
        _, g, cur = heapq.heappop(heap)
        if g > res.dist.get(cur, float("inf")):
            continue
        expansions += 1
        if target is not None:
            h = manhattan(cur, target)
            if h < best_h:
                best_h = h
                res.best = cur
            if cur == target:
                break
        for dx, dy in STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            c = cost(nxt)
            if c is None:
                continue
            ng = g + c
            if ng > max_dist or ng >= res.dist.get(nxt, float("inf")):
                continue
            res.dist[nxt] = ng
            res.parent[nxt] = cur
            f = ng + (weight * manhattan(nxt, target) if target is not None else 0)
            heapq.heappush(heap, (f, ng, nxt))
    return res


def reachable(
    starts: list[Vec2],
    passable: Callable[[Vec2], bool],
    is_goal: Callable[[Vec2], bool],
    h: Callable[[Vec2], int],
    max_expansions: int,
    weight: float = 2.0,
) -> bool:
    """Есть ли путь из любой стартовой клетки до цели (жадный A* с нескольких стартов).
    Только факт существования: не дотянулись за бюджет — False (проверим позже снова)."""
    seen = set(starts)
    heap = [(weight * h(s), 0, s) for s in starts]
    heapq.heapify(heap)
    expansions = 0
    while heap and expansions < max_expansions:
        _, g, cur = heapq.heappop(heap)
        expansions += 1
        if is_goal(cur):
            return True
        for dx, dy in STEPS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in seen or not passable(nxt):
                continue
            seen.add(nxt)
            heapq.heappush(heap, (g + 1 + weight * h(nxt), g + 1, nxt))
    return False
