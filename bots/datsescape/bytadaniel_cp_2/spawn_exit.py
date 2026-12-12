from __future__ import annotations

from collections import deque
from typing import Any

if __package__:
    from .geometry import DIRS, DIR_NAMES, _dist, _euclid
    from .memory import MapMemory
    from .tactics import unknown_look_dirs
else:
    from geometry import DIRS, DIR_NAMES, _dist, _euclid
    from memory import MapMemory
    from tactics import unknown_look_dirs


def _in_spawn_zone(p: tuple[int, int], spawn_center: tuple[int, int]) -> bool:
    return max(abs(p[0] - spawn_center[0]), abs(p[1] - spawn_center[1])) <= 2


def plan_spawn_exit(
    mice: list[dict[str, Any]],
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    commands: list[dict[str, Any]],
    paths_out: dict[str, list[list[int]]],
    skip_ids: set[str] | None = None,
) -> set[str]:
    """Coordinate ordered 1st->5th exit when multiple mice share a 3x3 spawn room.

    Mice inside the spawn box are sorted by BFS distance to the nearest known exit corridor
    outside the spawn box, then routed in column order (nearest exits first so trailing
    mice can step into the doorway on the same turn without final-cell collisions).
    """
    if memory.spawn_center is None or (memory.turn - memory.respawn_turn) > 10:
        return set()

    sx, sy = memory.spawn_center
    spawn_mice: list[tuple[dict[str, Any], tuple[int, int], str]] = []
    for m in mice:
        mid = str(m.get("id", ""))
        if skip_ids and mid in skip_ids:
            continue
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        mp = (int(pos[0]), int(pos[1]))
        if _in_spawn_zone(mp, memory.spawn_center):
            spawn_mice.append((m, mp, mid))
    if len(spawn_mice) < 2:
        return set()

    # Outer tiles just beyond the 3x3 spawn area that lead outward
    exit_doors: list[tuple[int, int]] = []
    for dx in range(-7, 8):
        for dy in range(-7, 8):
            if max(abs(dx), abs(dy)) < 3:
                continue
            p = (sx + dx, sy + dy)
            if p in memory.known and p not in memory.walls and p not in memory.pits and p not in memory.teleports and p not in danger:
                exit_doors.append(p)

    # Multi-source BFS from all outer exit tiles inward toward the spawn box (geometry only)
    door_dist: dict[tuple[int, int], int] = {}
    q: deque[tuple[int, int]] = deque()
    for d in exit_doors:
        door_dist[d] = 0
        q.append(d)
    while q:
        cur = q.popleft()
        dc = door_dist[cur]
        if dc >= 14:
            continue
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in door_dist or nxt not in memory.known:
                continue
            if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports:
                continue
            door_dist[nxt] = dc + 1
            q.append(nxt)

    # Sort spawn mice: reachable & closest to exit first, deeper toward center breaks ties
    ordered = sorted(
        spawn_mice,
        key=lambda item: (
            0 if item[1] in door_dist else 1,
            door_dist.get(item[1], 999),
            _euclid(item[1], memory.exit_center),
            -int(item[0].get("hp", 100)),
            item[2],
        ),
    )

    handled: set[str] = set()
    used_facing: set[str] = set()

    for rank, (m, mp, mid) in enumerate(ordered):
        facing_now = str(m.get("facing") or m.get("dir") or m.get("direction") or "").lower()
        speed = max(1, int(m.get("speed", 5)))
        hp = int(m.get("hp", 100))
        cheese = int((m.get("pocket") or {}).get("cheese", m.get("cheese", 0)))
        if cheese > 0 and hp <= 50:
            continue

        # If mouse has no reachable exit outside spawn yet, rotate to open unseen directions
        if mp not in door_dist:
            u_dirs = unknown_look_dirs(mp, facing_now, memory)
            if u_dirs:
                pick = next((d for d in u_dirs if d not in used_facing), u_dirs[rank % len(u_dirs)])
                used_facing.add(pick)
                commands.append({"id": mid, "facing": pick})
                handled.add(mid)
            continue

        # Build greedy-BFS outward path up to speed steps (prefer deeper outer exit tiles)
        # First compute BFS from mp to best reachable exit tile (chebyshev >= 3 and as deep/far as possible)
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        dist_m: dict[tuple[int, int], int] = {mp: 0}
        bfs_q: deque[tuple[int, int]] = deque([mp])
        outer_cands: list[tuple[int, int]] = []
        while bfs_q:
            cur = bfs_q.popleft()
            d_c = dist_m[cur]
            if cur != mp and cur not in occupied and cur not in danger and not _in_spawn_zone(cur, memory.spawn_center):
                outer_cands.append(cur)
            if d_c >= min(speed + 2, 7):
                continue
            for dx, dy in DIRS:
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in dist_m or nxt not in memory.known:
                    continue
                if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports or nxt in danger:
                    continue
                dist_m[nxt] = d_c + 1
                parent[nxt] = cur
                bfs_q.append(nxt)

        chosen_path: list[tuple[int, int]] = []
        if outer_cands:
            best_target = min(
                outer_cands,
                key=lambda c: (
                    _euclid(c, memory.exit_center) * 2.0
                    - dist_m[c] * 1.2
                    + memory.visited_counts.get(c, 0) * 1.5
                ),
            )
            c = best_target
            rev: list[tuple[int, int]] = []
            while c != mp and c in parent:
                rev.append(c)
                c = parent[c]
            rev.reverse()
            chosen_path = rev[:speed]
            while chosen_path and chosen_path[-1] in occupied:
                chosen_path.pop()

        # Fallback: step closer to doorway inside spawn (following leader in column)
        if not chosen_path:
            nbr_cands = []
            for dx, dy in DIRS:
                np = (mp[0] + dx, mp[1] + dy)
                if (
                    0 <= np[0] < memory.arena_w
                    and 0 <= np[1] < memory.arena_h
                    and np in memory.known
                    and np not in memory.walls
                    and np not in memory.pits
                    and np not in memory.teleports
                    and np not in danger
                    and np not in occupied
                ):
                    nbr_cands.append(np)
            if nbr_cands:
                best_nbr = min(nbr_cands, key=lambda p: (door_dist.get(p, 999), _euclid(p, memory.exit_center)))
                if door_dist.get(best_nbr, 999) <= door_dist.get(mp, 999):
                    chosen_path = [best_nbr]

        if chosen_path:
            occupied.discard(mp)
            occupied.add(chosen_path[-1])
            commands.append({"id": mid, "path": [[p[0], p[1]] for p in chosen_path]})
            paths_out[mid] = [[p[0], p[1]] for p in chosen_path]
            handled.add(mid)
        else:
            # Stay ordered: turn toward unseen side if any, else wait facing exit
            u_dirs = unknown_look_dirs(mp, facing_now, memory)
            if u_dirs:
                commands.append({"id": mid, "facing": u_dirs[0]})
                handled.add(mid)

    return handled
