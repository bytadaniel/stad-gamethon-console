from __future__ import annotations

from typing import Any

if __package__:
    from .geometry import DIRS, DIR_NAMES, BehaviorProfile, _dist, _euclid
    from .loot_priority import assign_loot_priorities, useful_cells_for
    from .memory import MapMemory
    from .navigation import evacuation_route
    from .pathfinding import _astar, _danger_cells, ball_danger_cells, find_frontier_path
    from .spawn_exit import plan_spawn_exit
    from .squad import plan_squad
    from .strategy import plan_hot_branch
    from .tactics import (
        check_solo_recall,
        emit_mouse_command,
        mid_ring_radius,
        select_behavior_profile,
        select_mouse_goal,
        try_enemy_dash,
        unknown_look_dirs,
    )
else:
    from geometry import DIRS, DIR_NAMES, BehaviorProfile, _dist, _euclid
    from loot_priority import assign_loot_priorities, useful_cells_for
    from memory import MapMemory
    from navigation import evacuation_route
    from pathfinding import _astar, _danger_cells, ball_danger_cells, find_frontier_path
    from spawn_exit import plan_spawn_exit
    from squad import plan_squad
    from strategy import plan_hot_branch
    from tactics import (
        check_solo_recall,
        emit_mouse_command,
        mid_ring_radius,
        select_behavior_profile,
        select_mouse_goal,
        try_enemy_dash,
        unknown_look_dirs,
    )


def plan_moves_with_paths(
    state: dict[str, Any], memory: MapMemory
) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
    """Plan per-mouse actions (heal, dash, move, turn, or squad recall) for one turn."""
    memory.update(state)
    memory.tactical_targets = {}
    mice = state.get("mice", [])
    if not mice:
        memory.squad_state = {}
        memory.squad_objectives = {}
        memory.branch_plan = {}
        return {"mice": []}, {}

    recall_cmd = check_solo_recall(mice, memory)
    if recall_cmd is not None:
        memory.squad_state = {}
        memory.squad_objectives = {}
        memory.branch_plan = {}
        return recall_cmd, {}

    danger = _danger_cells(state, memory)
    ball_danger = ball_danger_cells(state, memory)
    occupied: set[tuple[int, int]] = set()
    reserved_steps: dict[int, set[tuple[int, int]]] = {}
    mid_r = mid_ring_radius(memory)
    profiles_by_id: dict[str, BehaviorProfile] = {}
    for m in mice:
        mid = str(m.get("id", ""))
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        mp = (int(pos[0]), int(pos[1]))
        occupied.add(mp)
        coins = int((m.get("pocket") or {}).get("coins", m.get("coins", 0)))
        has_cap = int((m.get("equipment") or {}).get("cap", 0)) > 0
        profiles_by_id[mid] = select_behavior_profile(
            _euclid(mp, memory.exit_center), mid_r, coins, has_cap, len(mice), memory
        )

    loot_assignment = assign_loot_priorities(mice, state, memory, danger, profiles_by_id)
    squad_orders = plan_squad(mice, memory, danger, ball_danger)
    squad_orders.update(plan_hot_branch(mice,memory,danger,ball_danger))
    commands: list[dict[str, Any]] = []
    paths_out: dict[str, list[list[int]]] = {}
    spawn_handled = plan_spawn_exit(
        mice, memory, danger, occupied, commands, paths_out, skip_ids=set(loot_assignment.goals)
    )
    claimed_goals: set[tuple[int, int]] = set()
    alive_ids = {str(m.get("id", "")) for m in mice}
    for cmid, (clg, _, _) in list(memory.locked_paths.items()):
        if cmid in alive_ids:
            for cgx in range(-1, 2):
                for cgy in range(-1, 2):
                    claimed_goals.add((clg[0] + cgx, clg[1] + cgy))

    for idx_m, m in enumerate(mice):
        mid = str(m.get("id", ""))
        if mid in spawn_handled:
            if mid in memory.squad_objectives:
                memory.squad_objectives[mid]['action'] = 'leave_spawn'
            continue
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        mp = (int(pos[0]), int(pos[1]))
        hp = int(m.get("hp", 100))
        pocket = m.get("pocket") or {}
        cheese = int(pocket.get("cheese", m.get("cheese", 0)))
        coins = int(pocket.get("coins", m.get("coins", 0)))
        speed = int(m.get("speed", 1))
        eq = m.get("equipment") or {}
        max_cheese = 2 + 2 * int(eq.get("belt", 0))
        has_cap = int(eq.get("cap", 0)) > 0
        has_margin = (hp > 50) or has_cap
        profile = profiles_by_id[mid]

        def local_action(kind,target=None,reason=None):
            objective = memory.squad_objectives.get(mid)
            if objective is not None:
                objective['local']={'type':kind,'target':list(target) if target is not None else None,
                                    'reason':reason or kind,'resume_target':objective.get('target')}

        if cheese > 0 and hp <= profile.heal_threshold:
            if mid in memory.squad_objectives:
                memory.squad_objectives[mid]['action'] = 'heal'
                local_action('heal',mp,'restore_hp')
            commands.append({"id": mid, "heal": 1})
            continue

        if (memory.branch_plan or not squad_orders or memory.squad_state.get('phase') == 'search') and try_enemy_dash(m, mid, mp, hp, coins, speed, mice, state, memory, occupied, commands, paths_out, profile,
                                                                                                                 finish_only=coins>0):
            if mid in memory.squad_objectives:
                memory.squad_objectives[mid]['action'] = 'combat'
                action=commands[-1]
                target=memory.tactical_targets.get(mid,{})
                local_action('attack' if action.get('target') else 'turn_for_attack',target.get('position'),'opportunistic_attack')
                memory.squad_objectives[mid]['local']['target_id']=target.get('id')
            continue

        facing_now = str(m.get("facing") or m.get("dir") or m.get("direction") or "").lower()
        facing_vec = DIR_NAMES.get(facing_now, (0, 0))
        front_cell = (mp[0] + facing_vec[0], mp[1] + facing_vec[1])
        unknown_dirs = unknown_look_dirs(mp, facing_now, memory)
        urgent_loot = hp <= 50 and cheese == 0 and loot_assignment.goals.get(mid) is not None
        order = squad_orders.get(mid)
        if order is not None and loot_assignment.goals.get(mid) is not None:
            item = loot_assignment.goals[mid]
            supply_path = _astar(mp,item,memory,danger,occupied,max_expansions=300,known_only=True)
            if supply_path and supply_path[-1] == item and len(supply_path) <= speed:
                urgent_loot = True
        if order is not None and not urgent_loot:
            objective = memory.squad_objectives[mid]
            if not order.path and mp not in danger:
                commands.append({'id':mid,'facing':order.look or facing_now or 'up'})
                paths_out[mid] = []
                inspecting = order.role in ('scout','connect','hot_leader','alternative','join_hot') or (
                    memory.squad_state.get('phase') == 'search' and not memory.squad_state.get('assignments'))
                objective['action'] = 'look' if inspecting else 'wait_for_squad'
                if order.role=='protected':
                    objective['action']='wait_for_scout'
            else:
                emit_mouse_command(
                    mid,mp,speed,facing_now,unknown_dirs,order.path,memory,danger,occupied,
                    reserved_steps,commands,paths_out,
                    stop_on_loot=useful_cells_for(m,loot_assignment,profile,memory),
                    avoid_stop={p for p,owner in loot_assignment.claimed_cells.items() if owner!=mid},
                    ball_danger=ball_danger,explore_only=order.role in ('scout','connect'),known_only=True,
                    verified_only=order.verified_only and mp not in danger,
                )
                last_action = commands[-1] if commands and commands[-1].get('id')==mid else {}
                objective['action'] = ('avoid_danger' if mp in danger else 'follow_assignment' if last_action.get('path')
                                       else 'wait_for_ball' if order.path and order.path[0] in ball_danger else 'path_blocked')
                if order.verified_only and mp not in danger and not last_action.get('path'):
                    objective['action']='wait_for_scout'
                if mp in danger:
                    end=last_action.get('path',[])[-1] if last_action.get('path') else mp
                    kind='dodge_ball' if mp in ball_danger else 'leave_trap' if mp in memory.pits|memory.teleports else 'dodge_enemy'
                    local_action(kind,end,'immediate_threat')
                elif any(p in ball_danger for p in order.path[:speed]):
                    end=last_action.get('path',[])[-1] if last_action.get('path') else mp
                    issued=[tuple(p) for p in last_action.get('path',[])]
                    kind='wait_ball' if not issued else 'approach_ball' if issued==order.path[:len(issued)] else 'detour_ball'
                    local_action(kind,end,'crossing_blocked_by_ball')
                elif last_action.get('path') and [tuple(p) for p in last_action['path']]!=order.path[:len(last_action['path'])]:
                    local_action('yield_to_ally',last_action['path'][-1],'friendly_path_conflict')
            continue
        elif order is not None:
            memory.squad_objectives[mid]['action'] = 'urgent_loot'
            local_action('loot',loot_assignment.goals[mid],'needed_supply' if hp<=50 and cheese==0 else 'nearby_useful_loot')
        if unknown_dirs and not urgent_loot and (
            (len(memory.frontiers) <= 2 and idx_m > 0)
            or ((memory.turn - memory.respawn_turn) <= 3 and idx_m >= 3 and front_cell in memory.walls)
        ):
            commands.append({"id": mid, "facing": unknown_dirs[idx_m % len(unknown_dirs)]})
            continue

        dq = memory.recent_pos.get(mid)
        in_loop = False
        if dq is not None and len(dq) >= 10:
            xs_q = [p[0] for p in dq]
            ys_q = [p[1] for p in dq]
            if (
                len(set(dq)) <= 4
                or (max(xs_q) - min(xs_q) <= 6 and max(ys_q) - min(ys_q) <= 6)
                or (len(dq) >= 14 and (len(set(dq)) <= 7 or sum(1 for pt in dq if memory.visited_counts.get(pt, 0) >= 4) >= 12))
            ):
                in_loop = True

        cautious = not has_margin
        _, progress_turn = memory.mouse_best_r.get(mid, (0, memory.turn))
        pursue_exit = bool(memory.exit_cells) or (
            memory.turn - memory.respawn_turn > 6
            and (coins > 0 or len(mice) == 1 or memory.turn >= 600 or memory.turn - progress_turn >= 20)
        )
        urgent_loot = hp <= 50 and cheese == 0 and loot_assignment.goals.get(mid) is not None
        if not squad_orders and pursue_exit and not urgent_loot:
            navigation = evacuation_route(mid, mp, facing_now, memory, danger, occupied, ball_danger)
            if navigation is not None and not (navigation[1] and mp in danger):
                nav_path, look = navigation
                if look:
                    commands.append({"id": mid, "facing": look})
                    paths_out[mid] = []
                else:
                    other_claims = {cp for cp, owner in loot_assignment.claimed_cells.items() if owner != mid}
                    emit_mouse_command(
                        mid, mp, speed, facing_now, unknown_dirs, nav_path, memory, danger,
                        occupied, reserved_steps, commands, paths_out,
                        stop_on_loot=useful_cells_for(m, loot_assignment, profile, memory),
                        avoid_stop=other_claims, ball_danger=ball_danger, explore_only=False, known_only=True,
                    )
                continue
        goal, loot_goal = select_mouse_goal(
            mid, mp, cheese, max_cheese, has_margin, in_loop, mice,
            loot_assignment.goals.get(mid), memory, danger, occupied, profile,
        )

        if in_loop:
            if dq is not None:
                dq.clear()
                dq.append(mp)
            memory.locked_paths.pop(mid, None)
            for bx in range(-3, 4):
                for by in range(-3, 4):
                    memory.bad_goals[(mp[0] + bx, mp[1] + by)] = memory.turn + 80
            if mid in memory.locked_goals:
                bad_g, _ = memory.locked_goals.pop(mid)
                for bx in range(-4, 5):
                    for by in range(-4, 5):
                        memory.bad_goals[(bad_g[0] + bx, bad_g[1] + by)] = memory.turn + 100

        path: list[tuple[int, int]] = []
        if not in_loop and not memory.exit_cells and loot_goal is None and mid in memory.locked_paths:
            lg, lp, ttl = memory.locked_paths[mid]
            if mp in lp:
                lp = lp[lp.index(mp) + 1 :]
            if ttl > 0 and lp and _dist(mp, lp[0]) == 1 and not any(p in memory.walls or p in memory.pits or p in memory.teleports for p in lp) and (lp[0] not in danger or ttl >= 8):
                memory.locked_paths[mid] = (lg, lp, ttl - 1)
                path = lp
                goal = lg
            else:
                memory.locked_paths.pop(mid, None)

        has_locked = (mid in memory.locked_goals) and not path
        if not path and (memory.exit_cells or loot_goal is not None or has_locked):
            path = _astar(mp, goal, memory, danger, occupied, max_expansions=5000 if memory.exit_cells else 3000, cautious=cautious, ball_danger=ball_danger,known_only=loot_goal is not None)
            if has_locked and (not path or path[-1] != goal):
                memory.locked_goals.pop(mid, None)
                path = []

        other_claims = {cp for cp, owner in loot_assignment.claimed_cells.items() if owner != mid}
        if (not path and not memory.exit_cells) or (len(path) <= 1 and (not path or path[-1] != goal) and mp != goal) or in_loop:
            bfs_path, best_f = find_frontier_path(
                mp, mid, memory, danger, occupied, claimed_goals, in_loop, profile, cautious=cautious, avoid_goals=other_claims, ball_danger=ball_danger
            )
            if best_f is not None:
                path = bfs_path

        stop_on_loot = useful_cells_for(m, loot_assignment, profile, memory) if mp not in memory.exit_cells else None
        emit_mouse_command(
            mid, mp, speed, facing_now, unknown_dirs, path, memory, danger, occupied, reserved_steps, commands, paths_out,
            stop_on_loot=stop_on_loot,
            avoid_stop=other_claims,
            ball_danger=ball_danger,
            explore_only=(not memory.exit_cells and loot_goal is None),
        )

    payload = {"mice": commands}
    memory.remember_command(payload, memory.turn)
    return payload, paths_out
