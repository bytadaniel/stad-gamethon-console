from __future__ import annotations

from collections import deque
import heapq
from typing import Any

if __package__:
    from .geometry import DIRS, DIR_NAMES, BehaviorProfile, _dist, _euclid
    from .memory import MapMemory
else:
    from geometry import DIRS, DIR_NAMES, BehaviorProfile, _dist, _euclid
    from memory import MapMemory


def _trace_ball(
    bx: int,
    by: int,
    vx: int,
    vy: int,
    memory: MapMemory,
    ball_danger: set[tuple[int, int]],
    uncertain: bool = False,
) -> None:
    ball_danger.add((bx,by))
    memory.ball_lanes[(bx,by)] = memory.turn+1
    states={(bx,by,vx,vy)}
    for _ in range(6):
        following=set()
        for cx,cy,dx,dy in states:
            ahead=(cx+dx,cy+dy)
            directions=[]
            if ahead not in memory.walls:
                directions.append((dx,dy))
            if ahead in memory.walls or ahead not in memory.known:
                directions.append((-dx,-dy))
            for ax,ay in directions:
                p=(cx+ax,cy+ay)
                if p in memory.walls:
                    following.add((cx,cy,ax,ay))
                    continue
                ball_danger.add(p);memory.ball_lanes[p]=memory.turn+1
                following.add((p[0],p[1],ax,ay))
                if p not in memory.known:
                    # Both sides could be closed at an unobserved one-cell pocket.
                    following.add((cx,cy,ax,ay))
        states=following
    if uncertain:
        # Unknown corridor wall: guard both directions near the last predicted line
        for sign in (-1, 1):
            ux, uy = bx, by
            for _ in range(6):
                ux += vx * sign
                uy += vy * sign
                if (ux, uy) in memory.walls:
                    break
                ball_danger.add((ux, uy))
                memory.ball_lanes[(ux,uy)] = memory.turn+1


def ball_danger_cells(state: dict[str, Any], memory: MapMemory) -> set[tuple[int, int]]:
    """Compute cells on active and recently seen ball trajectories for the next turn."""
    ball_danger: set[tuple[int, int]] = set()
    seen_now: set[tuple[int, int]] = set()
    for b in list(state.get("balls") or ()) + list(state.get("traps") or ()):
        if not isinstance(b, dict):
            continue
        pos = b.get("position") or b.get("pos")
        if not pos:
            continue
        bx, by = int(pos[0]), int(pos[1])
        d = b.get("direction") or b.get("dir") or b.get("facing")
        vx, vy = 0, 0
        if isinstance(d, (list, tuple)) and len(d) >= 2:
            vx, vy = int(d[0]), int(d[1])
        elif isinstance(d, str):
            vx, vy = DIR_NAMES.get(d.lower(), (0, 0))
        if vx != 0 or vy != 0:
            seen_now.add((bx, by))
            _trace_ball(bx, by, vx, vy, memory, ball_danger)
    for tb in getattr(memory, "tracked_balls", ()):
        pos = tb["pos"]
        max_age = 6 if tb.get("uncertain") else 14
        if pos in seen_now or (memory.turn - tb["seen_turn"]) > max_age:
            continue
        _trace_ball(pos[0], pos[1], tb["vx"], tb["vy"], memory, ball_danger, uncertain=tb.get("uncertain", False))
    return ball_danger


def _danger_cells(state: dict[str, Any], memory: MapMemory) -> set[tuple[int, int]]:
    """Compute cells threatened by rolling balls, enemy mice, and suspected pits."""
    danger = ball_danger_cells(state, memory)
    danger.update(memory.pits)
    danger.update(memory.teleports)

    for e in state.get("enemy") or state.get("enemies") or ():
        pos = e.get("position") or e.get("pos") or [e.get("x", 0), e.get("y", 0)]
        ex, ey = int(pos[0]), int(pos[1])
        danger.add((ex, ey))
        for dx, dy in DIRS:
            danger.add((ex + dx, ey + dy))
        ef = str(e.get("facing") or e.get("dir") or e.get("direction") or "").lower()
        evx, evy = DIR_NAMES.get(ef, (0, 0))
        if evx != 0 or evy != 0:
            for k in range(2, 5):
                epx, epy = ex + evx * k, ey + evy * k
                if (epx, epy) in memory.walls:
                    break
                danger.add((epx, epy))
                if int(e.get("dashCooldown", 0)) == 0 and k <= 3:
                    for sdx, sdy in DIRS:
                        sx, sy = epx + sdx, epy + sdy
                        if (sx, sy) not in memory.walls:
                            danger.add((sx, sy))
    for sp, exp in list(memory.suspected_pits.items()):
        if exp > memory.turn:
            danger.add(sp)
        else:
            memory.suspected_pits.pop(sp, None)
    return danger


def _astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    max_expansions: int = 2500,
    cautious: bool = False,
    ball_danger: set[tuple[int, int]] | None = None,
    known_only: bool = False,
    heuristic_weight: float = 1.1,
    strategic: bool = False,
) -> list[tuple[int, int]]:
    if start == goal:
        return []
    pq: list[tuple[float, float, tuple[int, int]]] = [(_dist(start, goal), 0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    expansions = 0

    best_node = start
    best_h = _dist(start, goal)
    bd = ball_danger or ()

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
            if known_only and nxt not in memory.known:
                continue
            if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports:
                continue
            if not strategic and nxt in danger and nxt not in bd and _dist(start, nxt) <= 4:
                continue
            step_cost = 0.8 if nxt in memory.safe_walked else 1.1
            if not strategic and nxt in memory.known and nxt in occupied and _dist(start, nxt) <= 2:
                step_cost += 12.0
            if nxt not in memory.known:
                step_cost = 2.0 if cautious else 1.4
            if nxt in memory.teleports:
                step_cost += 20.0
            if not strategic and nxt in bd:
                step_cost += 6.0
            elif not strategic and nxt in danger:
                step_cost += 50.0
            vc = memory.visited_counts.get(nxt, 0)
            if vc > 0 and not strategic:
                step_cost += min(vc * 0.15, 2.0)

            ng = g + step_cost
            if ng < g_score.get(nxt, 1e18):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(pq, (ng + _dist(nxt, goal) * heuristic_weight, ng, nxt))

    path: list[tuple[int, int]] = []
    cur = best_node
    while cur != start and cur in came_from:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return path


def safe_route_detour(start, route, memory, danger, occupied, first_reserved=()):
    """Find a short known bypass around a currently unsafe route segment."""
    targets = {p for p in route[:20] if p != start and p not in danger and p not in occupied}
    if not targets:
        return []
    queue = deque([start])
    parent,depth = {},{start:0}
    while queue and len(depth)<2000:
        p = queue.popleft()
        if p in targets:
            result = []
            while p != start:
                result.append(p)
                p = parent[p]
            return list(reversed(result))
        if depth[p]>=12:
            continue
        for dx,dy in DIRS:
            q = (p[0]+dx,p[1]+dy)
            if q in depth or q not in memory.known or q in memory.walls or q in memory.pits or q in memory.teleports:
                continue
            if q in danger or q in occupied or (p==start and q in first_reserved):
                continue
            parent[q],depth[q] = p,depth[p]+1
            queue.append(q)
    return []


def _is_sealed_pocket(start_unk: tuple[int, int], origin_f: tuple[int, int], memory: MapMemory) -> bool:
    """Return True if an unknown side behind frontier origin_f is completely enclosed by walls/known cells."""
    q: deque[tuple[int, int]] = deque([start_unk])
    seen: set[tuple[int, int]] = {start_unk, origin_f}
    unk_count = 0
    boundary = set()
    while q:
        cur = q.popleft()
        unk_count += 1
        if unk_count >= 12:
            return False
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in seen:
                continue
            if not (0 <= nxt[0] < memory.arena_w and 0 <= nxt[1] < memory.arena_h):
                continue
            if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports:
                continue
            if nxt in memory.known:
                boundary.add(nxt)
                continue
            seen.add(nxt)
            q.append(nxt)
    # Known floor is not a wall. A tiny unknown gap can connect two known
    # passages whose current route runs all the way around the labyrinth.
    reached = {origin_f}
    known_queue = deque([(origin_f,0)])
    while known_queue:
        p,d = known_queue.popleft()
        if d >= unk_count+2:
            continue
        for dx,dy in DIRS:
            n = (p[0]+dx,p[1]+dy)
            if n in reached or n not in memory.known or n in memory.walls or n in memory.pits or n in memory.teleports:
                continue
            reached.add(n)
            known_queue.append((n,d+1))
    return boundary <= reached


def _score_frontier(
    f: tuple[int, int],
    mp: tuple[int, int],
    bfs_dist: dict[tuple[int, int], int],
    memory: MapMemory,
    profile: BehaviorProfile,
) -> float:
    r_mp = _euclid(mp, memory.exit_center)
    spawn_r = _euclid(memory.spawn_center, memory.exit_center) if memory.spawn_center is not None else r_mp
    frustration = max(0, memory.turn - memory.last_new_known_turn)
    df = _euclid(f, memory.exit_center)
    open_nbrs = sum(
        1 for dx, dy in DIRS
        if (f[0] + dx, f[1] + dy) not in memory.walls and (f[0] + dx, f[1] + dy) not in memory.pits
    )
    unk_dirs = [
        (dx, dy) for dx, dy in DIRS
        if 0 <= f[0] + dx < memory.arena_w and 0 <= f[1] + dy < memory.arena_h
        and (f[0] + dx, f[1] + dy) not in memory.known
    ]
    junc_adj = -15.0 if open_nbrs >= 3 else (40.0 if open_nbrs <= 1 else (25.0 if len(unk_dirs) == 1 else 0.0))
    dead_pocket_pen = 0.0
    if unk_dirs:
        sealed = all(_is_sealed_pocket((f[0] + dx, f[1] + dy), f, memory) for dx, dy in unk_dirs)
        if sealed:
            dead_pocket_pen = 600.0
        else:
            enclosed = True
            for dx, dy in unk_dirs:
                ux, uy = f[0] + dx, f[1] + dy
                px, py = -dy, dx  # perpendicular axis
                front_walled = any((f[0] + k * dx, f[1] + k * dy) in memory.walls for k in (1, 2, 3, 4))
                adj_walls = sum(1 for wx, wy in DIRS if (ux + wx, uy + wy) in memory.walls)
                side_walled = (
                    any((ux + s * px, uy + s * py) in memory.walls for s in (1, 2))
                    and any((ux - s * px, uy - s * py) in memory.walls for s in (1, 2))
                )
                if not (adj_walls >= 2 or (front_walled and side_walled)):
                    enclosed = False
                    break
            if enclosed:
                dead_pocket_pen = 350.0
    if f in memory.junctions:
        junc_adj -= 10.0
    if bfs_dist[f] <= 14 and open_nbrs >= 2 and df <= r_mp and dead_pocket_pen == 0.0:
        junc_adj -= 12.0
    pull_excess = max(0.0, profile.center_pull - 1.0)
    outward_w = 3.0 + 3.0 * pull_excess
    outward_pen = max(0.0, df - r_mp) * outward_w if (pull_excess > 0.2 or r_mp < spawn_r - 20.0) else 0.0
    solo_pioneer = profile.name == "solo_pioneer"
    if profile.center_pull >= 1.4 or solo_pioneer:
        local_bonus = -15.0 if (bfs_dist[f] <= 4 and dead_pocket_pen == 0.0 and df <= r_mp - 2.0) else 0.0
    else:
        local_bonus = -55.0 if (bfs_dist[f] <= 6 and dead_pocket_pen == 0.0 and df <= r_mp + 2.0) else 0.0
    fresh_w = -35.0 if solo_pioneer else -12.0
    fresh_margin = -2.0 if (solo_pioneer or profile.center_pull >= 1.4) else 3.0
    fresh_bonus = fresh_w if (memory.visited_counts.get(f, 0) == 0 and df <= r_mp + fresh_margin and dead_pocket_pen == 0.0) else 0.0
    visit_w = (4.0 if solo_pioneer else 2.5) + min(frustration, 25) * 0.45
    df_w = 3.5 * profile.center_pull
    dist_step = max(0.2, 0.35 - 0.1 * pull_excess)
    long_thresh = 80 + int(25 * pull_excess)
    dist_pen = dist_step * bfs_dist[f] + max(0, bfs_dist[f] - long_thresh) * 0.6
    return (
        df_w * df
        + dist_pen
        + memory.visited_counts.get(f, 0) * visit_w
        + outward_pen
        + local_bonus
        + junc_adj
        + fresh_bonus
        + dead_pocket_pen
    )


def find_frontier_path(
    mp: tuple[int, int],
    mid: str,
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    claimed_goals: set[tuple[int, int]],
    in_loop: bool,
    profile: BehaviorProfile,
    cautious: bool = False,
    avoid_goals: set[tuple[int, int]] | None = None,
    ball_danger: set[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """Run weighted Dijkstra over known cells to pick and cache the best frontier route."""
    if not memory.frontiers:
        return [], None

    bd = ball_danger or ()
    static_danger = danger - set(bd) if bd else danger
    for allow_risk in (False, True):
        pq_bfs: list[tuple[int, tuple[int, int]]] = [(0, mp)]
        bfs_parent: dict[tuple[int, int], tuple[int, int]] = {}
        bfs_cost: dict[tuple[int, int], int] = {mp: 0}
        bfs_dist: dict[tuple[int, int], int] = {mp: 0}
        found_frontiers: list[tuple[int, int]] = []
        visited_bfs: set[tuple[int, int]] = set()
        while pq_bfs and len(visited_bfs) < 25000:
            cost_cur, cur = heapq.heappop(pq_bfs)
            if cur in visited_bfs:
                continue
            visited_bfs.add(cur)
            if cur != mp and cur in memory.frontiers and cur not in claimed_goals and (not avoid_goals or cur not in avoid_goals) and (allow_risk or cur not in danger):
                if allow_risk or memory.bad_goals.get(cur, 0) <= memory.turn:
                    found_frontiers.append(cur)
            for dx, dy in DIRS:
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in visited_bfs or nxt not in memory.known:
                    continue
                if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports:
                    continue
                if not allow_risk and (nxt in memory.pits or nxt in memory.teleports or nxt in static_danger):
                    continue
                unwalked_cost = 6 if cautious else 3
                w_step = 2 if nxt in memory.safe_walked else unwalked_cost
                if nxt in bd:
                    w_step += 4
                if nxt in memory.pits or nxt in memory.teleports:
                    w_step += 80
                if nxt in occupied and _dist(mp, nxt) <= 2:
                    w_step += 8
                nc = cost_cur + w_step
                if nc < bfs_cost.get(nxt, 10**9):
                    bfs_cost[nxt] = nc
                    bfs_dist[nxt] = bfs_dist[cur] + 1
                    bfs_parent[nxt] = cur
                    heapq.heappush(pq_bfs, (nc, nxt))

        if not found_frontiers:
            continue

        if in_loop:
            far_f = [f for f in found_frontiers if _dist(mp, f) >= 8]
            if far_f:
                found_frontiers = far_f
        if memory.spawn_center is not None and (memory.turn - memory.respawn_turn) > 6:
            outer_cut = _euclid(memory.spawn_center, memory.exit_center) - 20.0
            inner_f = [f for f in found_frontiers if _euclid(f, memory.exit_center) < outer_cut]
            if inner_f:
                found_frontiers = inner_f

        since_spawn = memory.turn - memory.respawn_turn
        if not in_loop and since_spawn <= 6:
            early_local = [f for f in found_frontiers if bfs_dist[f] <= 30]
            if early_local:
                found_frontiers = early_local

        if not in_loop and since_spawn > 6:
            r_mp_now = _euclid(mp, memory.exit_center)
            spawn_r_now = _euclid(memory.spawn_center, memory.exit_center) if memory.spawn_center is not None else r_mp_now
            pull_excess = max(0.0, profile.center_pull - 1.0)
            sector_lim = 80 + int(25 * pull_excess)
            band_w = max(20.0, 40.0 - 15.0 * pull_excess)
            sector_f = [f for f in found_frontiers if bfs_dist[f] <= sector_lim and _euclid(f, memory.exit_center) < spawn_r_now - 8.0]
            pool_for_min = sector_f if sector_f else found_frontiers
            min_df = min(_euclid(f, memory.exit_center) for f in pool_for_min)
            deep_band = [
                f for f in pool_for_min
                if _euclid(f, memory.exit_center) <= min_df + band_w
                or (bfs_dist[f] <= 8 and _euclid(f, memory.exit_center) <= r_mp_now + 6.0)
            ]
            if deep_band:
                found_frontiers = deep_band

        best_f = min(found_frontiers, key=lambda f: _score_frontier(f, mp, bfs_dist, memory, profile))
        for cgx in range(-1, 2):
            for cgy in range(-1, 2):
                claimed_goals.add((best_f[0] + cgx, best_f[1] + cgy))
        memory.locked_goals[mid] = (best_f, 20)
        p_bfs: list[tuple[int, int]] = []
        c = best_f
        while c != mp and c in bfs_parent:
            p_bfs.append(c)
            c = bfs_parent[c]
        p_bfs.reverse()
        if p_bfs:
            memory.locked_paths[mid] = (best_f, p_bfs, 10)
        return p_bfs, best_f

    return [], None
