"""Замкнутый симулятор на синтетическом лабиринте: позиции следуют командам бота, туман открывается обзором.

Блоки 2x2 (коридоры и стены толщиной 2), выход 5x5 в центре, петли (braid) и комнаты; опционально люки
(50 урона, раз и навсегда активны). Нет врагов, шаров, лута и телепортов. Нужен тестам и для сравнения:
    python3 sim_maze.py --flags field=0 --seeds 1-6 [--macro 25] [--hatch 0.009] [--turns 600]
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

Vec2 = Tuple[int, int]
DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def maze(seed: int, macro: int = 25, braid: float = 0.15, rooms: int = 6) -> Tuple[Set[Vec2], int]:
    """(пол, размер). macro — нечётное число узлов по стороне; период 4 клетки."""
    rnd = random.Random(seed)
    half = macro // 2
    centre = 4 * half + 6 | 1
    floor: Set[Vec2] = set()

    def block(bx: int, by: int) -> None:  # блок 2x2 в координатах блоков от центра
        for dx in (0, 1):
            for dy in (0, 1):
                floor.add((centre + 2 * bx + dx, centre + 2 * by + dy))

    def inside(n: Vec2) -> bool:
        return abs(n[0]) <= half and abs(n[1]) <= half

    def link(a: Vec2, b: Vec2) -> None:
        block(2 * a[0], 2 * a[1])
        block(a[0] + b[0], a[1] + b[1])
        block(2 * b[0], 2 * b[1])

    links: Set[frozenset] = set()
    start = (half, half)
    seen = {start}
    stack = [start]
    while stack:
        a = stack[-1]
        opts = [n for dx, dy in DIRS.values() for n in [(a[0] + dx, a[1] + dy)] if inside(n) and n not in seen]
        if not opts:
            stack.pop()
            continue
        b = rnd.choice(opts)
        seen.add(b)
        stack.append(b)
        links.add(frozenset((a, b)))
        link(a, b)
    for a in sorted(seen):
        for dx, dy in ((1, 0), (0, 1)):
            b = (a[0] + dx, a[1] + dy)
            if inside(b) and frozenset((a, b)) not in links and rnd.random() < braid:
                link(a, b)
    for _ in range(rooms):
        rx, ry = rnd.randrange(-half, half - 1), rnd.randrange(-half, half - 1)
        for bx in range(2 * rx, 2 * rx + 5):
            for by in range(2 * ry, 2 * ry + 5):
                block(bx, by)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            floor.add((centre + dx, centre + dy))
    return floor, 2 * centre + 1


def pocket_map() -> Tuple[Set[Vec2], int, Set[Vec2], List[Vec2]]:
    """Случай test-25: развилка; на восток — карман из четырёх комнат почти у выхода по прямой, но без
    прохода; верная дорога уходит на север, вдвое длиннее. (пол, размер, клетки кармана, старты)."""
    size = 163  # центр 81
    floor: Set[Vec2] = set()

    def rect(x0: int, y0: int, x1: int, y1: int) -> None:
        floor.update((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))

    rect(31, 121, 43, 122)                       # от развилки к карману
    for rx in (43, 63):                          # комнаты 16x12, двери шириной 2
        for ry in (97, 113):
            rect(rx, ry, rx + 15, ry + 11)
    rect(59, 101, 62, 102)
    rect(59, 119, 62, 120)
    rect(69, 109, 70, 112)
    pocket = set(floor) - {(x, y) for x in range(31, 35) for y in (121, 122)}
    rect(31, 121, 32, 146)                       # старт -> развилка
    rect(31, 41, 32, 122)                        # верная дорога: север ...
    rect(31, 41, 82, 42)                         # ... восток ...
    rect(81, 41, 82, 82)                         # ... юг к выходу
    rect(79, 79, 83, 83)
    return floor, size, pocket, [(31, 141), (32, 141), (31, 143), (32, 143)]


def bfs(floor: Set[Vec2], starts: List[Vec2]) -> Dict[Vec2, int]:
    dist = {c: 0 for c in starts}
    q = list(starts)
    for c in q:
        for dx, dy in DIRS.values():
            n = (c[0] + dx, c[1] + dy)
            if n in floor and n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


def view(floor: Set[Vec2], pos: Vec2, facing: str, radius: int = 30) -> Tuple[Set[Vec2], Set[Vec2]]:
    """Обзор передней полуплоскости по лучам (стена закрывает) + соседние клетки."""
    cells, walls = {pos}, set()
    fx, fy = DIRS[facing]
    base = math.atan2(fy, fx)
    for k in range(-30, 31):
        a = base + k * math.pi / 60
        cx, cy = math.cos(a), math.sin(a)
        for r in range(1, radius):
            c = (int(round(pos[0] + cx * r)), int(round(pos[1] + cy * r)))
            if c not in floor:
                walls.add(c)
                break
            cells.add(c)
    for dx, dy in DIRS.values():
        c = (pos[0] + dx, pos[1] + dy)
        (cells if c in floor else walls).add(c)
    return cells, walls


def run(
    floor: Set[Vec2], size: int, starts: List[Vec2], turns: int = 600, hatch: float = 0.0, seed: int = 0,
    plan: Any = None, memory: Any = None, coins: Tuple[int, ...] = (),
    trace: Optional[List[Dict[str, Vec2]]] = None,
) -> Dict[str, Any]:
    if plan is None:
        from planner import MapMemory, plan_moves_with_paths
        plan, memory = plan_moves_with_paths, MapMemory()
    c0 = size // 2
    exits = {(c0 + dx, c0 + dy) for dx in range(-2, 3) for dy in range(-2, 3)}
    rnd = random.Random(seed)
    near = set(bfs(floor, [starts[0]]))
    spawn_d = bfs(floor, [starts[0]])
    pits = {c for c in sorted(near) if rnd.random() < hatch and spawn_d[c] > 27 and c not in exits}
    mice = [
        {"id": f"m{i}", "position": list(p), "facing": "up", "hp": 100, "speed": 5, "pocket": {"cheese": 0, "coins": coins[i] if i < len(coins) else 0},
         "equipment": {}} for i, p in enumerate(starts)
    ]
    known: Set[Vec2] = set()
    walked: Set[Vec2] = {tuple(s) for s in starts}
    fired: Dict[Vec2, int] = {}
    moves: List[Dict[str, Any]] = []
    out: List[int] = []
    deaths = steps = fresh = standing = mouse_turns = two = explore_turns = 0
    ms: List[float] = []
    for turn in range(1, turns + 1):
        cells, walls = set(), set()
        explorers = 0
        for m in mice:
            c, w = view(floor, tuple(m["position"]), m["facing"])
            explorers += len(c - known) >= 3
            cells |= c
            walls |= w
            known |= c
        two += explorers >= 2
        explore_turns += 1
        if trace is not None:
            trace.append({m["id"]: tuple(m["position"]) for m in mice})
        state = {"roundId": f"sim-{seed}", "turnNo": turn, "size": [size, size], "mice": [dict(m) for m in mice],
                 "cells": [list(c) for c in cells], "walls": [list(c) for c in walls], "moves": moves}
        t0 = time.perf_counter()
        payload, _ = plan(state, memory)
        ms.append(1000 * (time.perf_counter() - t0))
        cmds = {c["id"]: c for c in payload["mice"]}
        moves = []
        for m in list(mice):
            cmd = cmds.get(m["id"]) or {}
            mouse_turns += 1
            if cmd.get("facing"):
                m["facing"] = cmd["facing"]
            path = [tuple(p) for p in cmd.get("path") or []][: m["speed"]]
            pos, n, reason = tuple(m["position"]), 0, "done"
            for c in path:
                if abs(c[0] - pos[0]) + abs(c[1] - pos[1]) != 1:
                    raise AssertionError(f"bad path {pos} {path}")
                if c not in floor:
                    reason = "wall"
                    break
                m["facing"] = next(k for k, d in DIRS.items() if d == (c[0] - pos[0], c[1] - pos[1]))
                pos, n = c, n + 1
                steps += 1
                fresh += c not in walked
                walked.add(c)
                if c in pits and turn >= fired.get(c, -99) + 5:
                    fired[c] = turn
                    m["hp"] -= 50
                    reason = "trap"
                    break
            standing += n == 0
            m["position"] = list(pos)
            moves.append({"mouseId": m["id"], "reason": reason, "steps": n, "position": list(pos)})
            if m["hp"] <= 0:
                mice.remove(m)
                deaths += 1
            elif pos in exits:
                mice.remove(m)
                out.append(turn)
        if not mice:
            break
    ms.sort()
    home = bfs(floor, sorted(exits))
    ideal = min(home.get(s, 0) for s in starts)  # 0 — по карте до выхода не дойти
    return {
        "first": out[0] if out else None, "last": turn if not mice else None, "out": len(out), "deaths": deaths,
        "ideal": math.ceil(ideal / 5), "revisit": 1 - fresh / max(1, steps), "standing": standing / max(1, mouse_turns),
        "two": two / max(1, explore_turns), "ms_med": ms[len(ms) // 2], "ms_p95": ms[int(len(ms) * 0.95)],
    }


def spawn(floor: Set[Vec2], size: int, seed: int, n: int = 5) -> List[Vec2]:
    """Отряд у случайного края лабиринта, далеко от центра."""
    c0 = size // 2
    far = sorted(c for c in floor if max(abs(c[0] - c0), abs(c[1] - c0)) >= c0 - 8)
    return list(bfs(floor, [random.Random(seed).choice(far)]))[:n]


def main() -> None:
    import config
    p = argparse.ArgumentParser()
    p.add_argument("--flags", default="")
    p.add_argument("--seeds", default="1-5")
    p.add_argument("--macro", type=int, default=25)
    p.add_argument("--hatch", type=float, default=0.0)
    p.add_argument("--turns", type=int, default=600)
    p.add_argument("--pocket", action="store_true", help="карта кармана test-25 вместо случайных")
    a = p.parse_args()
    config.configure(a.flags)
    if a.pocket:
        floor, size, pocket, starts = pocket_map()
        for coins in ((0, 0, 0, 0), (0, 0, 3, 4), (2, 2, 4, 4)):
            trace: List[Dict[str, Vec2]] = []
            r = run(floor, size, starts, a.turns, a.hatch, 1, coins=coins, trace=trace)
            spent = {f"m{i}": sum(t.get(f"m{i}") in pocket for t in trace) for i in range(len(starts))}
            print(f"coins={coins} {a.flags or 'default'} ходов в кармане: {spent} сумма={sum(spent.values())}",
                  f"хотя бы одна={sum(any(p in pocket for p in t.values()) for t in trace)} первая={r['first']}",
                  f"последняя={r['last']} вышли={r['out']} идеал={r['ideal']}", flush=True)
        return
    lo, _, hi = a.seeds.partition("-")
    for seed in range(int(lo), int(hi or lo) + 1):
        floor, size = maze(seed, a.macro)
        r = run(floor, size, spawn(floor, size, seed), a.turns, a.hatch, seed)
        print(f"seed={seed} {a.flags or 'default':8s}", " ".join(
            f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
