from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIR_NAMES = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}


def _dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class MapMemory:
    def __init__(self) -> None:
        self.walls: set[tuple[int, int]] = set()
        self.known: set[tuple[int, int]] = set()
        self.pits: set[tuple[int, int]] = set()
        self.teleports: set[tuple[int, int]] = set()
        self.exit_cells: set[tuple[int, int]] = set()
        self.arena_w: int = 900
        self.arena_h: int = 900
        self.exit_center: tuple[int, int] = (450, 450)
        self.exit_reachable: bool = False
        self.locked_goals: dict[str, tuple[tuple[int, int], int]] = {}
        self.recent_pos: dict[str, deque[tuple[int, int]]] = {}
        self.visited_counts: dict[tuple[int, int], int] = {}
        self.frontiers: set[tuple[int, int]] = set()
        self.turn: int = 0

    def update(self, state: dict[str, Any]) -> None:
        self.turn = int(state.get("turnNo") or state.get("turn") or (self.turn + 1))
        ms = state.get("mapSize") or state.get("arenaSize") or state.get("size")
        if isinstance(ms, (list, tuple)) and len(ms) >= 2:
            self.arena_w, self.arena_h = int(ms[0]), int(ms[1])
            self.exit_center = (self.arena_w // 2, self.arena_h // 2)
        elif isinstance(ms, dict):
            w = ms.get("x") or ms.get("width") or ms.get("w")
            h = ms.get("y") or ms.get("height") or ms.get("h")
            if w and h:
                self.arena_w, self.arena_h = int(w), int(h)
                self.exit_center = (self.arena_w // 2, self.arena_h // 2)

        for ex_key in ("evacuation", "evacuationCells", "exit", "exitCells"):
            evac = state.get(ex_key)
            if isinstance(evac, list) and evac:
                for c in evac:
                    if isinstance(c, (list, tuple)) and len(c) >= 2:
                        self.exit_cells.add((int(c[0]), int(c[1])))
                    elif isinstance(c, dict) and "x" in c and "y" in c:
                        self.exit_cells.add((int(c["x"]), int(c["y"])))
                if self.exit_cells:
                    sx = sum(c[0] for c in self.exit_cells) // len(self.exit_cells)
                    sy = sum(c[1] for c in self.exit_cells) // len(self.exit_cells)
                    self.exit_center = (sx, sy)

        for cell in state.get("cells") or ():
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                p = (int(cell[0]), int(cell[1]))
                self.known.add(p)
                if p not in self.walls and p not in self.pits:
                    self.frontiers.add(p)

        for cell in state.get("walls") or ():
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                p = (int(cell[0]), int(cell[1]))
                self.walls.add(p)
                self.known.add(p)
                self.frontiers.discard(p)

        for trap in state.get("traps", []):
            if isinstance(trap, dict):
                pos = trap.get("position") or trap.get("pos") or [trap.get("x", 0), trap.get("y", 0)]
                p = (int(pos[0]), int(pos[1]))
                t = trap.get("type", "")
                self.known.add(p)
                if t == "pit":
                    self.pits.add(p)
                elif t == "teleport":
                    self.teleports.add(p)

        for m in state.get("mice") or ():
            pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
            mp = (int(pos[0]), int(pos[1]))
            mid = str(m.get("id", ""))
            self.visited_counts[mp] = self.visited_counts.get(mp, 0) + 1
            dq = self.recent_pos.setdefault(mid, deque(maxlen=16))
            dq.append(mp)
        # Prune frontiers that are no longer adjacent to unknown
        if self.frontiers:
            to_drop = [
                f for f in list(self.frontiers)
                if f in self.walls or f in self.pits or all(
                    (f[0] + dx, f[1] + dy) in self.known
                    or not (0 <= f[0] + dx < self.arena_w and 0 <= f[1] + dy < self.arena_h)
                    for dx, dy in DIRS
                )
            ]
            for f in to_drop:
                self.frontiers.discard(f)


def _danger_cells(state: dict[str, Any], memory: MapMemory) -> set[tuple[int, int]]:
    danger: set[tuple[int, int]] = set()
    for b in state.get("balls") or ():
        pos = b.get("position") or b.get("pos") or [b.get("x", 0), b.get("y", 0)]
        bx, by = int(pos[0]), int(pos[1])
        d = b.get("dir") or b.get("direction") or ""
        vx, vy = DIR_NAMES.get(str(d).lower(), (0, 0))
        for step in range(0, 8):
            danger.add((bx + vx * step, by + vy * step))
    for e in state.get("enemy") or state.get("enemies") or ():
        pos = e.get("position") or e.get("pos") or [e.get("x", 0), e.get("y", 0)]
        ex, ey = int(pos[0]), int(pos[1])
        danger.add((ex, ey))
        for dx, dy in DIRS:
            danger.add((ex + dx, ey + dy))
    return danger


def _astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    max_expansions: int = 2500,
) -> list[tuple[int, int]]:
    if start == goal:
        return []
    pq: list[tuple[float, float, tuple[int, int]]] = [(_dist(start, goal), 0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    expansions = 0

    best_node = start
    best_h = _dist(start, goal)

    while pq and expansions < max_expansions:
        _, g, cur = heapq.heappop(pq)
        expansions += 1
        if cur == goal:
            best_node = cur
            break
        h_cur = _dist(cur, goal)
        if h_cur < best_h:
            best_h = h_cur
            best_node = cur

        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < memory.arena_w and 0 <= nxt[1] < memory.arena_h):
                continue
            if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports:
                continue
            if nxt in danger and _dist(start, nxt) <= 4:
                continue
            if nxt in occupied and _dist(start, nxt) <= 2:
                continue

            step_cost = 1.0
            if nxt not in memory.known:
                step_cost = 1.8
            if nxt in memory.teleports:
                step_cost += 20.0
            if nxt in danger:
                step_cost += 50.0
            vc = memory.visited_counts.get(nxt, 0)
            if vc > 0:
                step_cost += min(vc * 0.15, 2.0)

            ng = g + step_cost
            if ng < g_score.get(nxt, 1e18):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(pq, (ng + _dist(nxt, goal) * 1.1, ng, nxt))

    path: list[tuple[int, int]] = []
    cur = best_node
    while cur != start and cur in came_from:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return path


def plan_moves_with_paths(
    state: dict[str, Any], memory: MapMemory
) -> tuple[list[dict[str, Any]], dict[str, list[list[int]]]]:
    memory.update(state)
    mice = state.get("mice", [])
    if not mice:
        return {"mice": []}, {}

    danger = _danger_cells(state, memory)
    occupied: set[tuple[int, int]] = set()
    for idx_m, m in enumerate(mice):
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        occupied.add((int(pos[0]), int(pos[1])))

    # Collect visible loot
    loot_items: list[tuple[int, int, str]] = []
    for c in state.get("coins") or ():
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            loot_items.append((int(c[0]), int(c[1]), "coin"))
        elif isinstance(c, dict):
            pos = c.get("position") or c.get("pos") or [c.get("x", 0), c.get("y", 0)]
            loot_items.append((int(pos[0]), int(pos[1]), "coin"))
    for c in state.get("cheese") or ():
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            loot_items.append((int(c[0]), int(c[1]), "cheese"))
        elif isinstance(c, dict):
            pos = c.get("position") or c.get("pos") or [c.get("x", 0), c.get("y", 0)]
            loot_items.append((int(pos[0]), int(pos[1]), "cheese"))

    commands: list[dict[str, Any]] = []
    paths_out: dict[str, list[list[int]]] = {}
    claimed_goals: set[tuple[int, int]] = set()

    for idx_m, m in enumerate(mice):
        mid = str(m.get("id", ""))
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        mp = (int(pos[0]), int(pos[1]))
        hp = int(m.get("hp", 100))
        cheese = int(m.get("cheese", 0))
        coins = int(m.get("coins", 0))
        speed = int(m.get("speed", 1))

        if hp <= 65 and cheese > 0:
            commands.append({"id": mid, "heal": min(cheese, 100 - hp)})
            continue

        # Opportunistic enemy dash if healthy and aligned
        dashed = False
        if hp >= 50:
            for e in state.get("enemy") or state.get("enemies") or ():
                epos = e.get("position") or e.get("pos")
                eid = e.get("id")
                if not epos or not eid:
                    continue
                ex, ey = int(epos[0]), int(epos[1])
                ehp = int(e.get("hp", 100))
                if hp < ehp and hp < 75:
                    continue
                dx_e, dy_e = ex - mp[0], ey - mp[1]
                if (dx_e == 0 or dy_e == 0) and 1 <= abs(dx_e) + abs(dy_e) <= max(1, speed):
                    sx = 0 if dx_e == 0 else (1 if dx_e > 0 else -1)
                    sy = 0 if dy_e == 0 else (1 if dy_e > 0 else -1)
                    facing = str(m.get("facing") or m.get("dir") or m.get("direction") or "").lower()
                    if DIR_NAMES.get(facing) != (sx, sy):
                        continue
                    line = [(mp[0] + sx * k, mp[1] + sy * k) for k in range(1, abs(dx_e) + abs(dy_e) + 1)]
                    if all(p in memory.known and p not in memory.walls and p not in memory.pits and p not in occupied for p in line):
                        commands.append({"id": mid, "target": str(eid), "path": [[p[0], p[1]] for p in line]})
                        paths_out[mid] = [[p[0], p[1]] for p in line]
                        occupied.discard(mp)
                        occupied.add(line[-1])
                        dashed = True
                        break
        if dashed:
            continue

        # Check if stuck in loop
        dq = memory.recent_pos.get(mid)
        in_loop = dq is not None and len(dq) >= 10 and len(set(dq)) <= 4

        # Choose goal
        goal = memory.exit_center
        if memory.exit_cells:
            goal = min(memory.exit_cells, key=lambda c: _dist(mp, c))

        # Pair/column escort: mice 2..4 prefer staying near lead mice (0..1) if close
        if idx_m >= 2 and len(mice) >= 3 and not memory.exit_cells and coins == 0:
            lead_pos = mice[idx_m % 2].get("position") or mice[idx_m % 2].get("pos")
            if lead_pos:
                lp = (int(lead_pos[0]), int(lead_pos[1]))
                if 4 < _dist(mp, lp) <= 20:
                    goal = lp
        if hp > 50 and coins < 5 and memory.turn < 700 and not in_loop:
            near_loot = [
                (lx, ly)
                for lx, ly, lt in loot_items
                if _dist(mp, (lx, ly)) <= 12 and (lx, ly) not in danger
            ]
            if near_loot:
                goal = min(near_loot, key=lambda c: _dist(mp, c))

        # Use locked frontier goal if valid
        if not in_loop and mid in memory.locked_goals:
            lg, ttl = memory.locked_goals[mid]
            if ttl > 0 and _dist(mp, lg) > 1 and lg in memory.frontiers:
                goal = lg
                memory.locked_goals[mid] = (lg, ttl - 1)
            else:
                memory.locked_goals.pop(mid, None)

        path = _astar(mp, goal, memory, danger, occupied, max_expansions=4000)

        # If stuck on wall or in loop, use fast BFS over known cells to find best reachable frontier
        if (len(path) <= 1 and mp != goal) or in_loop:
            if memory.frontiers:
                # BFS over known cells up to 1500 nodes
                q_bfs: deque[tuple[int, int]] = deque([mp])
                bfs_parent: dict[tuple[int, int], tuple[int, int]] = {}
                bfs_dist: dict[tuple[int, int], int] = {mp: 0}
                found_frontiers: list[tuple[int, int]] = []
                while q_bfs and len(bfs_dist) < 1500:
                    cur = q_bfs.popleft()
                    if cur != mp and cur in memory.frontiers and cur not in claimed_goals and cur not in danger:
                        found_frontiers.append(cur)
                        if len(found_frontiers) >= 12 and bfs_dist[cur] >= 4:
                            break
                    for dx, dy in DIRS:
                        nxt = (cur[0] + dx, cur[1] + dy)
                        if nxt in bfs_dist or nxt not in memory.known:
                            continue
                        if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports or nxt in danger:
                            continue
                        bfs_dist[nxt] = bfs_dist[cur] + 1
                        bfs_parent[nxt] = cur
                        q_bfs.append(nxt)

                if found_frontiers:
                    best_f = min(
                        found_frontiers,
                        key=lambda f: (
                            _dist(f, memory.exit_center)
                            + 0.2 * bfs_dist[f]
                            + memory.visited_counts.get(f, 0) * 12
                            - (5 if bfs_dist[f] >= 4 else 0)
                        ),
                    )
                    claimed_goals.add(best_f)
                    memory.locked_goals[mid] = (best_f, 20)
                    p_bfs: list[tuple[int, int]] = []
                    c = best_f
                    while c != mp and c in bfs_parent:
                        p_bfs.append(c)
                        c = bfs_parent[c]
                    p_bfs.reverse()
                    path = p_bfs
        if not path:
            # Fallback: try any safe neighbor
            for dx, dy in DIRS:
                np = (mp[0] + dx, mp[1] + dy)
                if (
                    0 <= np[0] < memory.arena_w
                    and 0 <= np[1] < memory.arena_h
                    and np not in memory.walls
                    and np not in memory.pits
                    and np not in occupied
                ):
                    path = [np]
                    break

        step_path: list[tuple[int, int]] = []
        for p in path[: max(1, speed)]:
            if p in danger:
                break
            step_path.append(p)
            if p not in memory.known:
                break
        if step_path:
            occupied.discard(mp)
            occupied.add(step_path[-1])
            commands.append({"id": mid, "path": [[p[0], p[1]] for p in step_path]})
        paths_out[mid] = [[p[0], p[1]] for p in path[:20]]

    return {"mice": commands}, paths_out
