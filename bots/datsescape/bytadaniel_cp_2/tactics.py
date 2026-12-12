from __future__ import annotations

from collections import deque
from typing import Any

if __package__:
    from .geometry import DIRS, DIR_NAMES, VEC_TO_NAME, BehaviorProfile, _dist, _euclid
    from .memory import MapMemory
    from .pathfinding import _astar, ball_danger_cells, safe_route_detour
else:
    from geometry import DIRS, DIR_NAMES, VEC_TO_NAME, BehaviorProfile, _dist, _euclid
    from memory import MapMemory
    from pathfinding import _astar, ball_danger_cells, safe_route_detour


def mid_ring_radius(memory: MapMemory) -> float:
    """Radius of the middle ring (~0.54 of arena half-size) switching from breakout to tactical mode."""
    return 0.54 * (min(memory.arena_w, memory.arena_h) / 2.0)


def select_behavior_profile(
    r_mp: float,
    mid_r: float,
    coins: int,
    has_cap: bool,
    mouse_count: int,
    memory: MapMemory,
) -> BehaviorProfile:
    """Tune center_pull, aggression, and cohesion dynamically for the current scenario."""
    if memory.exit_cells or (coins >= 2 and r_mp <= mid_r):
        return BehaviorProfile(
            name="evacuate",
            center_pull=2.0,
            aggression=0.25,
            cohesion=0.2,
            heal_threshold=65,
            coin_radius=4 if memory.exit_cells else 6,
            equip_radius=5,
        )
    if mouse_count == 1 and r_mp <= memory.best_r + 45.0:
        return BehaviorProfile(
            name="solo_pioneer",
            center_pull=1.7,
            aggression=0.6,
            cohesion=0.0,
            heal_threshold=55,
            coin_radius=6,
            equip_radius=10,
        )
    if r_mp > mid_r:
        return BehaviorProfile(
            name="breakout",
            center_pull=1.6,
            aggression=1.0,
            cohesion=1.0,
            heal_threshold=50,
            coin_radius=6,
            equip_radius=10,
        )
    return BehaviorProfile(
        name="mid_search",
        center_pull=1.0,
        aggression=0.65,
        cohesion=0.45,
        heal_threshold=50 if has_cap else 60,
        coin_radius=12,
        equip_radius=12,
    )


def check_solo_recall(mice: list[dict[str, Any]], memory: MapMemory) -> dict[str, Any] | None:
    """Recall a lone mouse only if empty-handed, low-HP (<=50), and still stuck on the outer rim."""
    if len(mice) != 1 or memory.turn >= 700 or memory.turn < memory.recall_cooldown or memory.exit_cells:
        return None
    m0 = mice[0]
    hp0 = int(m0.get("hp", 100))
    pocket = m0.get("pocket") or {}
    c0 = int(pocket.get("coins", m0.get("coins", 0)))
    ch0 = int(pocket.get("cheese", m0.get("cheese", 0)))
    eq = m0.get("equipment") or {}
    has_gear = any(int(eq.get(k, 0) or 0) > 0 for k in ("cap", "armor", "boots", "belt"))
    if hp0 > 50 or c0 > 0 or ch0 > 0 or has_gear:
        return None

    p0 = m0.get("position") or m0.get("pos") or [m0.get("x", 0), m0.get("y", 0)]
    r0 = int(_euclid((int(p0[0]), int(p0[1])), memory.exit_center))
    spawn_r0 = _euclid(memory.spawn_center, memory.exit_center) if memory.spawn_center is not None else float(r0)
    if r0 < spawn_r0 - 20 or r0 <= memory.best_r + 60:
        return None
    if (memory.turn - memory.respawn_turn) >= 12 or (memory.turn - memory.best_r_turn) > 80:
        memory.recall_cooldown = memory.turn + 40
        return {"recall": True, "mice": []}
    return None


def try_enemy_dash(
    m: dict[str, Any],
    mid: str,
    mp: tuple[int, int],
    hp: int,
    coins: int,
    speed: int,
    mice: list[dict[str, Any]],
    state: dict[str, Any],
    memory: MapMemory,
    occupied: set[tuple[int, int]],
    commands: list[dict[str, Any]],
    paths_out: dict[str, list[list[int]]],
    profile: BehaviorProfile,
    finish_only: bool = False,
) -> bool:
    if int(m.get("dashCooldown", 0)) > 0 or hp < 30 or (profile.aggression < 0.85 and coins >= 2 and hp < 75):
        return False
    boots = int((m.get("equipment") or {}).get("boots", 0))
    dash_range = 8 + 2 * boots
    cheese = int((m.get("pocket") or {}).get("cheese", m.get("cheese", 0)))
    ball_danger = ball_danger_cells(state, memory)
    facing = str(m.get("facing") or m.get("dir") or m.get("direction") or "").lower()
    candidates = []
    spawn_d = _dist(mp, memory.spawn_center or mp)
    enemies = state.get("enemy") or state.get("enemies") or ()
    ehp_edge = int(40 * max(0.0, profile.aggression - 0.5))
    turn_min_hp = max(60, 85 - int(20 * profile.aggression))
    for e in enemies:
        epos = e.get("position") or e.get("pos")
        eid = str(e.get("id") or "")
        if not epos or not eid:
            continue
        if int(e.get("immunityTurns") or 0) > 0:
            continue
        if e.get("seenBy") is not None and mid not in e["seenBy"]:
            continue
        ex, ey = int(epos[0]), int(epos[1])
        ehp = int(e.get("hp", 100))
        dx_e, dy_e = ex - mp[0], ey - mp[1]
        dist_e = abs(dx_e) + abs(dy_e)
        if not ((dx_e == 0 or dy_e == 0) and 1 <= dist_e <= dash_range + 3):
            continue
        if profile.aggression < 0.85 and memory.turn <= 15 and spawn_d <= 4 and dist_e < 2:
            continue
        sx = 0 if dx_e == 0 else (1 if dx_e > 0 else -1)
        sy = 0 if dy_e == 0 else (1 if dy_e > 0 else -1)
        ef = str(e.get("facing") or e.get("dir") or e.get("direction") or "").lower()
        enemy_facing_us = DIR_NAMES.get(ef) == (-sx, -sy)
        damage = 20 if enemy_facing_us else 50 if DIR_NAMES.get(ef) == (sx, sy) else 30
        if int((e.get("equipment") or {}).get("armor", 0)) > 0:
            damage = 0
        lethal = damage >= ehp
        if finish_only and not lethal:
            continue
        boost = dist_e > dash_range
        if boost and (not lethal or cheese < 2):
            continue
        allies_near = sum(
            1 for am in mice
            if str(am.get("id", "")) != mid
            and _dist((int((am.get("position") or am.get("pos"))[0]), int((am.get("position") or am.get("pos"))[1])), (ex, ey)) <= 4
        )
        if ehp > hp + ehp_edge and (ehp > 50 or profile.aggression < 0.5) and allies_near == 0 and enemy_facing_us:
            continue
        line = [(mp[0] + sx * k, mp[1] + sy * k) for k in range(1, dist_e + 1)]
        if not all(p in memory.known and p not in memory.walls and p not in memory.pits and p not in memory.teleports and p not in occupied for p in line):
            continue
        if hp<=50 and not int((m.get('equipment')or{}).get('cap',0)) and any(p not in memory.safe_walked for p in line[:-1]):
            continue
        # The final path cell identifies the enemy; the mouse stops before it.
        if any(p in ball_danger for p in line[:-1]) or (dist_e == 1 and mp in ball_danger):
            continue
        ready = DIR_NAMES.get(facing) == (sx, sy)
        candidates.append(((ready, lethal, damage, -int(boost), -dist_e, eid),
                           e, line, sx, sy, allies_near, enemy_facing_us, boost))

    for _, e, line, sx, sy, allies_near, enemy_facing_us, boost in sorted(candidates, key=lambda c: c[0], reverse=True):
        eid = str(e["id"])
        ehp = int(e.get("hp", 100))
        dist_e = len(line)
        if DIR_NAMES.get(facing) == (sx, sy):
            action = {"id": mid, "target": eid, "path": [[p[0], p[1]] for p in line]}
            if boost:
                action["boost"] = True
            commands.append(action)
            memory.tactical_targets[mid]={'id':eid,'position':list(line[-1])}
            paths_out[mid] = [[p[0], p[1]] for p in line]
            occupied.discard(mp)
            occupied.add(line[-2] if len(line) > 1 else mp)
            return True
        if mp not in ball_danger and hp >= turn_min_hp and (ehp <= 75 or hp >= ehp or allies_near > 0 or not enemy_facing_us) and dist_e >= 2:
            other_enemies = sum(
                1 for oe in enemies
                if str(oe.get("id", "")) != eid
                and _dist(mp, (int((oe.get("position") or oe.get("pos") or [0, 0])[0]), int((oe.get("position") or oe.get("pos") or [0, 0])[1]))) <= 5
            )
            if other_enemies == 0:
                commands.append({"id": mid, "facing": VEC_TO_NAME[(sx, sy)]})
                memory.tactical_targets[mid]={'id':eid,'position':list(line[-1])}
                return True
    return False


def unknown_look_dirs(mp: tuple[int, int], facing_now: str, memory: MapMemory) -> list[str]:
    return [
        name for name, (dx, dy) in (("up", (0, -1)), ("right", (1, 0)), ("down", (0, 1)), ("left", (-1, 0)))
        if name != facing_now
        and 0 <= mp[0] + dx < memory.arena_w
        and 0 <= mp[1] + dy < memory.arena_h
        and (mp[0] + dx, mp[1] + dy) not in memory.walls
        and ((mp[0] + dx, mp[1] + dy) not in memory.known or (mp[0] + 2 * dx, mp[1] + 2 * dy) not in memory.known)
    ]


def select_mouse_goal(
    mid: str,
    mp: tuple[int, int],
    cheese: int,
    max_cheese: int,
    has_margin: bool,
    in_loop: bool,
    mice: list[dict[str, Any]],
    assigned_loot: tuple[int, int] | None,
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    profile: BehaviorProfile,
) -> tuple[tuple[int, int], tuple[int, int] | None]:
    goal = memory.exit_center
    if memory.exit_cells:
        goal = min(memory.exit_cells, key=lambda c: _dist(mp, c))

    loot_goal: tuple[int, int] | None = None
    if not in_loop and mp not in memory.exit_cells:
        if assigned_loot is not None and assigned_loot != mp and assigned_loot not in danger:
            loot_goal = assigned_loot
            goal = assigned_loot
            memory.locked_goals.pop(mid, None)
        elif profile.cohesion >= 0.4 and len(mice) >= 2 and (memory.turn - memory.respawn_turn) > 4:
            allies_pos = [
                (int((am.get("position") or am.get("pos"))[0]), int((am.get("position") or am.get("pos"))[1]))
                for am in mice if str(am.get("id", "")) != mid
            ]
            if allies_pos:
                lead_pos = min(allies_pos, key=lambda a: _euclid(a, memory.exit_center))
                lag_limit = int(28 - 12 * profile.cohesion)
                if _dist(mp, lead_pos) > lag_limit and _euclid(mp, memory.exit_center) > _euclid(lead_pos, memory.exit_center) + (lag_limit - 4):
                    kp = _astar(mp, lead_pos, memory, danger, occupied, max_expansions=900, cautious=True, known_only=True)
                    if kp and kp[-1] == lead_pos:
                        loot_goal = lead_pos
                        goal = lead_pos
        if loot_goal is None and (not has_margin or cheese < max_cheese) and memory.remembered_loot:
            want_cheese_dist = 14 if (not has_margin or cheese == 0) else 8
            rem = [
                k for k, v in memory.remembered_loot.items()
                if ((v == "cheese" and cheese < max_cheese and _dist(mp, k) <= want_cheese_dist) or v == "bag" or (v == "equip" and not has_margin))
                and k not in danger and _dist(mp, k) >= 1
            ]
            if rem:
                cand_rem = min(rem, key=lambda c: _dist(mp, c))
                test_p = _astar(mp, cand_rem, memory, danger, occupied, max_expansions=600, cautious=not has_margin)
                if test_p:
                    loot_goal = cand_rem
                    goal = cand_rem
                else:
                    memory.remembered_loot.pop(cand_rem, None)
        has_short_lock = mid in memory.locked_paths and len(memory.locked_paths[mid][1]) <= 8
        if not has_margin and loot_goal is None and len(mice) >= 2 and not has_short_lock:
            healthy_allies = [
                (int((am.get("position") or am.get("pos"))[0]), int((am.get("position") or am.get("pos"))[1]))
                for am in mice
                if str(am.get("id", "")) != mid
                and (int(am.get("hp", 100)) > 50 or int((am.get("equipment") or {}).get("cap", 0)) > 0)
            ]
            if healthy_allies:
                lead_ally = min(healthy_allies, key=lambda a: _dist(a, memory.exit_center))
                if _dist(mp, lead_ally) > 10:
                    kp = _astar(mp, lead_ally, memory, danger, occupied, max_expansions=1000, cautious=True, known_only=True)
                    if kp and kp[-1] == lead_ally:
                        loot_goal = lead_ally
                        goal = lead_ally
            else:
                allies = [
                    (int((am.get("position") or am.get("pos"))[0]), int((am.get("position") or am.get("pos"))[1]))
                    for am in mice if str(am.get("id", "")) != mid
                ]
                if allies:
                    nearest_ally = min(allies, key=lambda a: _dist(mp, a))
                    if _dist(mp, nearest_ally) > 14 and _euclid(mp, memory.exit_center) > _euclid(nearest_ally, memory.exit_center) + 4:
                        kp = _astar(mp, nearest_ally, memory, danger, occupied, max_expansions=1000, cautious=True, known_only=True)
                        if kp and kp[-1] == nearest_ally:
                            loot_goal = nearest_ally
                            goal = nearest_ally

    if not in_loop and loot_goal is None and not memory.exit_cells and mid in memory.locked_goals:
        lg, ttl = memory.locked_goals[mid]
        if ttl > 0 and lg != mp and lg in memory.frontiers and memory.bad_goals.get(lg, 0) <= memory.turn:
            memory.locked_goals[mid] = (lg, ttl - 1)
            goal = lg
        else:
            if ttl <= 0 and lg in memory.frontiers:
                memory.bad_goals[lg] = memory.turn + 50
            memory.locked_goals.pop(mid, None)

    return goal, loot_goal


def emit_mouse_command(
    mid: str,
    mp: tuple[int, int],
    speed: int,
    facing_now: str,
    unknown_dirs: list[str],
    path: list[tuple[int, int]],
    memory: MapMemory,
    danger: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
    reserved_steps: dict[int, set[tuple[int, int]]],
    commands: list[dict[str, Any]],
    paths_out: dict[str, list[list[int]]],
    stop_on_loot: set[tuple[int, int]] | None = None,
    avoid_stop: set[tuple[int, int]] | None = None,
    ball_danger: set[tuple[int, int]] | None = None,
    explore_only: bool = False,
    known_only: bool = False,
    verified_only: bool = False,
) -> None:
    step_path: list[tuple[int, int]] = []
    dead_tip_rejected = False
    for k_step, p in enumerate(path[: max(1, speed)]):
        if known_only and p not in memory.known:
            break
        if verified_only and p not in memory.safe_walked:
            break
        if p in danger or p in memory.walls or p in memory.pits or p in memory.teleports:
            break
        if k_step == 0 and p in reserved_steps.get(0, ()):
            break
        if explore_only and k_step == len(path) - 1 and p in memory.frontiers and p not in memory.safe_walked:
            prev_c = step_path[-1] if step_path else mp
            sdx, sdy = p[0] - prev_c[0], p[1] - prev_c[1]
            # Dead-end tip: wall directly ahead and both sides already known -> don't waste a step onto it
            if (
                (p[0] + sdx, p[1] + sdy) in memory.walls
                and (p[0] - sdy, p[1] + sdx) in memory.known
                and (p[0] + sdy, p[1] - sdx) in memory.known
            ):
                memory.frontiers.discard(p)
                memory.bad_goals[p] = memory.turn + 80
                dead_tip_rejected = True
                break
        step_path.append(p)
        if stop_on_loot and p in stop_on_loot:
            break
        if p not in memory.known:
            break
        if explore_only and len(step_path) >= 2 and p in memory.frontiers and p not in memory.safe_walked:
            open_n = sum(
                1 for dx, dy in DIRS
                if (p[0] + dx, p[1] + dy) not in memory.walls and (p[0] + dx, p[1] + dy) not in memory.pits
            )
            if open_n <= 2 or (k_step + 1 < len(path) and path[k_step + 1] in memory.frontiers):
                break
    while step_path and (
        step_path[-1] in occupied
        or (mp not in danger and memory.ball_lanes.get(step_path[-1], 0) > memory.turn)
        or (avoid_stop and step_path[-1] in avoid_stop)
    ):
        step_path.pop()

    if not step_path and ball_danger and mp not in danger and path and path[0] in ball_danger:
        detour = safe_route_detour(mp,path,memory,danger,occupied,reserved_steps.get(0,()))
        if detour and (not verified_only or all(p in memory.safe_walked for p in detour)):
            step_path = detour[:max(1,speed)]
            if stop_on_loot:
                for i,p in enumerate(step_path):
                    if p in stop_on_loot:
                        step_path = step_path[:i+1]
                        break
            while step_path and avoid_stop and step_path[-1] in avoid_stop:
                step_path.pop()

    waiting_for_ball = bool(
        not step_path
        and ball_danger
        and mp not in danger
        and path
        and path[0] in ball_danger
        and path[0] not in memory.walls
    )
    near_spawn_stall = (
        memory.spawn_center is not None
        and _dist(mp, memory.spawn_center) <= 4
        and (memory.turn - memory.respawn_turn) >= 2
    )
    if waiting_for_ball:
        # Hold on safe tile facing the ball corridor so the mouse crosses next tick instead of fleeing
        dx_b, dy_b = path[0][0] - mp[0], path[0][1] - mp[1]
        look_dir = VEC_TO_NAME.get((dx_b, dy_b), facing_now or "up")
        commands.append({"id": mid, "facing": look_dir})
    elif not step_path and not dead_tip_rejected and (mp in danger or near_spawn_stall or (path and path[0] not in danger)):
        best_aside = None
        best_aside_score = 10**9
        for dx, dy in DIRS:
            np = (mp[0] + dx, mp[1] + dy)
            if (
                0 <= np[0] < memory.arena_w
                and 0 <= np[1] < memory.arena_h
                and np not in memory.walls
                and np not in memory.pits
                and np not in memory.teleports
                and (not known_only or np in memory.known)
                and (not verified_only or np in memory.safe_walked)
                and np not in danger
                and np not in occupied
                and np not in reserved_steps.get(0, ())
                and memory.ball_lanes.get(np, 0) <= memory.turn
            ):
                sc = memory.visited_counts.get(np, 0) * 10 + _dist(np, memory.exit_center) * 0.1
                if near_spawn_stall and memory.spawn_center is not None and (memory.turn - memory.respawn_turn) >= 7:
                    sc -= _dist(np, memory.spawn_center) * 50.0
                if sc < best_aside_score:
                    best_aside_score = sc
                    best_aside = np
        if best_aside is not None:
            step_path = [best_aside]
        elif mp in danger:
            # Multi-step escape when standing in danger (e.g., ball lane) and all 1-step neighbors are walled/occupied
            max_esc = min(max(2, speed), 5)
            q_esc: deque[tuple[tuple[int, int], list[tuple[int, int]]]] = deque([(mp, [])])
            seen_esc: set[tuple[int, int]] = {mp}
            esc_path: list[tuple[int, int]] | None = None
            while q_esc:
                cur_e, ep = q_esc.popleft()
                if ep and cur_e not in danger and cur_e not in occupied and memory.ball_lanes.get(cur_e, 0) <= memory.turn:
                    esc_path = ep
                    break
                if len(ep) >= max_esc:
                    continue
                for dx, dy in DIRS:
                    np = (cur_e[0] + dx, cur_e[1] + dy)
                    if np in seen_esc or not (0 <= np[0] < memory.arena_w and 0 <= np[1] < memory.arena_h):
                        continue
                    if np in memory.walls or np in memory.pits or np in memory.teleports:
                        continue
                    if known_only and np not in memory.known:
                        continue
                    if verified_only and np not in memory.safe_walked:
                        continue
                    if not ep and np in reserved_steps.get(0, ()):
                        continue
                    seen_esc.add(np)
                    q_esc.append((np, ep + [np]))
            if esc_path is not None:
                step_path = esc_path

    if step_path:
        occupied.discard(mp)
        occupied.add(step_path[-1])
        for k_step, sp in enumerate(step_path):
            reserved_steps.setdefault(k_step, set()).add(sp)
        commands.append({"id": mid, "path": [[p[0], p[1]] for p in step_path]})
    elif not waiting_for_ball and (not path or mp in danger):
        if unknown_dirs:
            commands.append({"id": mid, "facing": unknown_dirs[0]})
        else:
            turn_seq = ("up", "right", "down", "left")
            li = (memory.look_dirs.get(mid, 0) + 1) % 4
            if turn_seq[li] == facing_now:
                li = (li + 1) % 4
            memory.look_dirs[mid] = li
            commands.append({"id": mid, "facing": turn_seq[li]})
    paths_out[mid] = [[p[0], p[1]] for p in path[:20]]
