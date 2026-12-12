"""Keep the evacuation objective across local exploration opportunities."""
from __future__ import annotations

if __package__:
    from .geometry import VEC_TO_NAME, _dist
    from .memory import MapMemory
    from .pathfinding import _astar
else:
    from geometry import VEC_TO_NAME, _dist
    from memory import MapMemory
    from pathfinding import _astar


def evacuation_route(mid, mp, facing, memory: MapMemory, danger, occupied, ball_danger):
    """Return a known route prefix and optional look direction; never issue a fog step."""
    goal = min(memory.exit_cells, key=lambda p: _dist(mp, p)) if memory.exit_cells else memory.exit_center
    cached = memory.exit_routes.get(mid)
    path = list(cached[1]) if cached and cached[0] == goal else []
    if mp in path:
        path = path[path.index(mp) + 1:]
    blocked = memory.walls | memory.pits | memory.teleports
    if not path or _dist(mp, path[0]) != 1 or any(p in blocked for p in path):
        path = _astar(mp, goal, memory, danger, occupied, max_expansions=5000,
                      ball_danger=ball_danger, heuristic_weight=2.8)
        if not path or path[-1] != goal:
            memory.exit_routes.pop(mid, None)
            return None
    memory.exit_routes[mid] = (goal, path)
    known_path = []
    for p in path:
        if p not in memory.known:
            break
        known_path.append(p)
    if known_path:
        return known_path, None
    direction = VEC_TO_NAME.get((path[0][0]-mp[0], path[0][1]-mp[1]))
    if direction and direction != facing:
        return [], direction
    # Directly ahead but still unobserved: use ordinary exploration rather
    # than waiting forever or pretending the cell is traversable.
    return None
