"""One shared advance/search/regroup plan, independent of movement execution."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

if __package__:
    from .geometry import DIRS, VEC_TO_NAME, _dist, _euclid
    from .pathfinding import _astar, _is_sealed_pocket
else:
    from geometry import DIRS, VEC_TO_NAME, _dist, _euclid
    from pathfinding import _astar, _is_sealed_pocket


NEAR = 60
GATHER = 12
BREAKTHROUGH = 12
STALL = 16


@dataclass
class SquadOrder:
    path: list[tuple[int, int]]
    target: tuple[int, int]
    role: str
    reason: str
    look: str | None = None
    verified_only: bool = False


def _tree(origin, floor, limit=120):
    dist, parent = {origin: 0}, {}
    queue = deque([origin])
    while queue and len(dist) < 25000:
        p = queue.popleft()
        if dist[p] >= limit:
            continue
        for dx, dy in DIRS:
            q = (p[0]+dx, p[1]+dy)
            if q in floor and q not in dist:
                dist[q] = dist[p]+1
                parent[q] = p
                queue.append(q)
    return dist, parent


def _path(start, target, parent):
    result = []
    p = target
    while p != start and p in parent:
        result.append(p)
        p = parent[p]
    return list(reversed(result)) if p == start else []


def _viable(p, memory):
    unknown = [(p[0]+dx, p[1]+dy) for dx,dy in DIRS
               if 0 <= p[0]+dx < memory.arena_w and 0 <= p[1]+dy < memory.arena_h
               and (p[0]+dx, p[1]+dy) not in memory.known]
    return bool(unknown) and not all(_is_sealed_pocket(q, p, memory) for q in unknown)


def _same_branch(path, other, floor=None):
    if not path or not other:
        return False
    if _dist(path[-1], other[-1]) <= 6:
        return True
    common = 0
    for a,b in zip(path, other):
        if a != b:
            break
        common += 1
    if common >= max(3, min(len(path),len(other))-2):
        return True
    if floor is None:
        return False
    shorter,longer = sorted((path,other),key=len)
    long_points = set(longer)
    def close(p):
        if p in long_points:
            return True
        for dx,dy in DIRS:
            q = (p[0]+dx,p[1]+dy)
            if q in long_points:
                return True
            if q in floor and any((q[0]+ax,q[1]+ay) in long_points for ax,ay in DIRS):
                return True
        return False
    near = [close(p) for p in shorter]
    # Adjacent lanes of one wide corridor are one branch, but two corridors
    # separated by a wall or two diverging tails remain distinct.
    return all(near[-3:]) and sum(near)>=0.8*len(near)


def plan_squad(mice, memory, danger, ball_danger):
    """Assign shared goals using only observed, reachable terrain.

    No commands are emitted here. Healing, hazard avoidance, collision handling
    and opportunistic loot remain the responsibility of the movement layer.
    """
    if len(mice) < 2:
        memory.squad_state = {}
        memory.squad_objectives = {}
        return {}
    positions = {str(m['id']): tuple(m['position']) for m in mice}
    members = sorted(positions)
    s = memory.squad_state
    floor = memory.known - memory.walls - memory.pits - memory.teleports
    # Do not plan a route through an active uncertain pit merely to keep formation.
    floor -= {p for p,until in memory.suspected_pits.items() if until > memory.turn}
    if not s or not set(s.get('members', ())) & set(members):
        anchor = min(positions.values(), key=lambda p: sum(_dist(p,q) for q in positions.values()))
        s = {'phase':'search', 'anchor':list(anchor), 'goal':None,
             'since':memory.turn, 'progress_turn':memory.turn,
             'base_radius':_euclid(anchor,memory.exit_center),
             'assignments':{}, 'rejected':[], 'reason':'new_squad'}
        memory.squad_state = s
    if s.get('version',1) < 2:
        # Version 1 used scout timeouts to ban a valid passage for everyone.
        # Clear those tactical bans on upgrade; physical hazards stay in memory.
        s.update(version=2,rejected=[],failed_scouts=[])
    s['members'] = members
    s['destination'] = list(memory.exit_center)
    s['mission'] = 'evacuate_squad'
    s['assignments'] = {mid:a for mid,a in s['assignments'].items() if mid in positions}
    s['rejected'] = [r for r in s['rejected'] if r[1] > memory.turn]
    s['failed_scouts'] = [r for r in s.get('failed_scouts',[]) if r[2] > memory.turn and r[0] in positions]
    s['connection_jobs'] = {mid:a for mid,a in s.get('connection_jobs',{}).items() if mid in positions}
    anchor = tuple(s['anchor'])
    if anchor not in floor:
        anchor = min(positions.values(), key=lambda p: sum(_dist(p,q) for q in positions.values()))
        s['anchor'] = list(anchor)
    floor.update(p for p in positions.values() if p not in memory.walls | memory.pits | memory.teleports)
    dist, parent = _tree(anchor, floor)
    distance_cache = {}
    long_distance_cache = {}

    def distances_to(goal):
        if goal not in distance_cache:
            distance_cache[goal] = _tree(goal,floor)[0]
        return distance_cache[goal]

    def can_scout(mid, goal):
        return (positions[mid] in dist
                and distances_to(goal).get(positions[mid],NEAR+1) <= NEAR
                and not any(r[0]==mid and tuple(r[1])==goal for r in s['failed_scouts']))
    rejected = {tuple(p) for p,_ in s['rejected']}

    def reject(goal, reason):
        s['rejected'].append([list(goal),memory.turn+80])
        s.update(phase='search', goal=None, assignments={}, since=memory.turn, reason=reason)

    # An actual exit supersedes exploration immediately, for every survivor.
    exits = [p for p in memory.exit_cells if p in floor]
    if exits:
        s.update(phase='evacuate', goal=list(min(exits,key=lambda p:_dist(anchor,p))),
                 reason='exit_observed', assignments={})
    elif s['phase'] in ('advance','regroup'):
        goal = tuple(s['goal'])
        remaining, _ = _tree(goal, floor)
        if any(p not in remaining for p in positions.values()):
            remaining, _ = _tree(goal,floor,len(floor))
            long_distance_cache[goal] = remaining
        if goal not in floor:
            reject(goal,'passage_blocked')
        else:
            total = sum(remaining.get(p,len(floor)+1) for p in positions.values())
            if total < s.get('best_remaining',float('inf')):
                s['best_remaining'] = total
                s['progress_turn'] = memory.turn
            reached = any(remaining.get(p,999) <= 2 for p in positions.values())
            gathered = all(remaining.get(p,999) <= GATHER for p in positions.values())
            onward = any(remaining.get(p,999) <= 8 and _viable(p,memory) for p in memory.frontiers)
            deeper = any(d <= 8 and _euclid(p,memory.exit_center) < _euclid(goal,memory.exit_center)-4
                         for p,d in remaining.items())
            if reached and not onward and not deeper and s['reason'] != 'next_search_sector':
                reject(goal,'branch_exhausted')
            elif reached and gathered:
                s.update(phase='search', anchor=list(goal), goal=None, assignments={},
                         base_radius=_euclid(goal,memory.exit_center), since=memory.turn,
                         reason='squad_arrived')
                anchor = goal
                dist,parent = _tree(anchor,floor)
            elif memory.turn-s['progress_turn'] >= STALL:
                reject(goal,'no_group_progress')
            else:
                s['phase'] = 'regroup' if reached else 'advance'

    if s['phase'] == 'search':
        rejected = {tuple(p) for p,_ in s['rejected']}
        candidates = [p for p in memory.frontiers if 2 <= dist.get(p,999) <= NEAR
                      and p not in danger and p not in rejected
                      and memory.bad_goals.get(p,0) <= memory.turn and _viable(p,memory)]
        inward = [p for p in candidates
                  if _euclid(p,memory.exit_center) <= s['base_radius']-BREAKTHROUGH]
        # A known prefix of the global exit route can identify a gateway that
        # the generic frontier scorer would ignore while orbiting a ring.
        optimistic, known = [], []
        if not inward and memory.turn-s.get('route_checked',-999) >= 4:
            s['route_checked'] = memory.turn
            optimistic = _astar(anchor,memory.exit_center,memory,danger,set(),
                                max_expansions=5000,ball_danger=ball_danger,heuristic_weight=2.8)
            known = []
            for p in optimistic:
                if p not in floor or len(known) >= NEAR:
                    break
                known.append(p)
            if known and _euclid(known[-1],memory.exit_center) <= s['base_radius']-BREAKTHROUGH and known[-1] not in rejected:
                inward.append(known[-1])
            if optimistic and optimistic[-1] == memory.exit_center and all(p in floor for p in optimistic):
                s.update(phase='evacuate',goal=list(memory.exit_center),assignments={},reason='exit_route_known')
        if inward and s['phase'] == 'search':
            goal = min(inward,key=lambda p:dist.get(p,NEAR)-2*(s['base_radius']-_euclid(p,memory.exit_center)))
            s.update(phase='advance',goal=list(goal),assignments={},since=memory.turn,
                     progress_turn=memory.turn,best_remaining=10**9,reason='deeper_passage_confirmed')
        elif s['phase'] == 'search':
            assignments = s['assignments']
            for mid,a in list(assignments.items()):
                goal = tuple(a['target'])
                remaining = distances_to(goal).get(positions[mid],999)
                if remaining < a.get('best_distance',999):
                    a.update(best_distance=remaining,progress_turn=memory.turn)
                expired = memory.turn-a.get('progress_turn',a['since']) >= STALL
                if goal not in candidates or not can_scout(mid,goal) or expired or remaining <= 1:
                    if expired:
                        s['failed_scouts'].append([mid,list(goal),memory.turn+STALL])
                    del assignments[mid]
            rejected_now = {tuple(p) for p,_ in s['rejected']}
            candidates = [p for p in candidates if p not in rejected_now]
            selected = [_path(anchor,tuple(a['target']),parent) for a in assignments.values()]
            selected = [p for p in selected if p]
            candidates.sort(key=lambda p:dist[p]+3*(_euclid(p,memory.exit_center)-s['base_radius'])
                            +5*memory.visited_counts.get(p,0))
            scouts = sorted(mice,key=lambda m:(-int((m.get('equipment') or {}).get('cap',0)),
                                              -int(m.get('hp',100)),str(m['id'])))
            for m in scouts:
                mid = str(m['id'])
                if mid in assignments:
                    continue
                for goal in candidates:
                    if not can_scout(mid,goal):
                        continue
                    path = _path(anchor,goal,parent)
                    if path and not any(_same_branch(path,other,floor) for other in selected):
                        assignments[mid] = {'target':list(goal),'since':memory.turn,
                                            'best_distance':distances_to(goal)[positions[mid]],'progress_turn':memory.turn}
                        selected.append(path)
                        break
            s['reason'] = 'branches_assigned' if assignments else 'looking_for_passage'
            if not assignments and len(known) >= 8 and known[-1] not in rejected:
                # No useful local branch: move the whole search base along
                # the known exit-directed corridor instead of staring forever.
                s.update(phase='advance',goal=list(known[-1]),assignments={},since=memory.turn,
                         progress_turn=memory.turn,best_remaining=10**9,reason='next_search_sector')

    orders = {}
    def route(mp, goal):
        d = distances_to(goal)
        if mp not in d:
            if goal not in long_distance_cache:
                long_distance_cache[goal] = _tree(goal,floor,len(floor))[0]
            d = long_distance_cache[goal]
            if mp not in d:
                return None
        path,p = [],mp
        while d[p] > 0 and len(path) < NEAR:
            options = [(p[0]+dx,p[1]+dy) for dx,dy in DIRS
                       if d.get((p[0]+dx,p[1]+dy),99999) < d[p]]
            p = min(options,key=lambda q:(d[q],q in positions.values(),q))
            path.append(p)
        return path

    connection_claims = []
    mouse_by_id = {str(m['id']):m for m in mice}
    ordered_ids = sorted(positions,key=lambda mid:(-int((mouse_by_id[mid].get('equipment') or {}).get('cap',0)),
                                                 -int(mouse_by_id[mid].get('hp',100)),mid))
    for mid in ordered_ids:
        mp = positions[mid]
        if s['phase'] in ('advance','regroup','evacuate'):
            goal = tuple(s['goal'])
            if s['phase'] == 'evacuate' and exits:
                goal = min(exits,key=lambda p:_dist(mp,p))
            path = route(mp,goal)
            role = 'evacuate' if s['phase'] == 'evacuate' else 'regroup' if s['phase']=='regroup' else 'advance'
            # Those already at the gateway yield its central tile to followers.
            if path is not None and len(path) <= 2 and role != 'evacuate':
                path = []
                role = 'hold'
        else:
            assignment = s['assignments'].get(mid)
            goal = tuple(assignment['target']) if assignment else anchor
            path = route(mp,goal)
            role = 'scout' if assignment else 'support'
            if role == 'support' and path is not None and len(path) <= 3:
                path = []
        reason = s['reason']
        if path is not None and long_distance_cache.get(goal,{}).get(mp,0)>120 and role != 'evacuate':
            role,reason = 'rejoin','known_long_route'
        if path is None:
            # A disconnected mouse searches its own component rather than
            # charging blindly through fog toward the rest of the squad.
            local,parents = _tree(mp,floor,NEAR)
            rendezvous = goal
            goals = [p for p in memory.frontiers if p in local and p not in danger and _viable(p,memory)
                     and not any(r[0]==mid and tuple(r[1])==p for r in s['failed_scouts'])]
            available = [p for p in goals if not any(other in local and _same_branch(_path(mp,p,parents),_path(mp,other,parents),floor)
                                                     for other,_ in connection_claims if other!=mp)]
            job = s['connection_jobs'].get(mid)
            if job:
                previous = tuple(job['target'])
                if local.get(previous,999) < job.get('best_distance',999):
                    job.update(best_distance=local[previous],progress_turn=memory.turn)
                expired = memory.turn-job.get('progress_turn',memory.turn)>=STALL
                if expired:
                    s['failed_scouts'].append([mid,list(previous),memory.turn+STALL])
                    available = [p for p in available if p!=previous]
                if previous not in available or expired or tuple(job.get('rendezvous',rendezvous))!=rendezvous:
                    job = None
            if job is None and available:
                target = min(available,key=lambda p:local[p]+3*_euclid(p,rendezvous))
                job = {'target':list(target),'progress_turn':memory.turn,'best_distance':local[target],
                       'rendezvous':list(rendezvous)}
            if job:
                s['connection_jobs'][mid] = job
                goal = tuple(job['target'])
                connection_claims.append((goal,mp))
            else:
                s['connection_jobs'].pop(mid,None)
                goal = next((other_mp for other,other_mp in connection_claims if other_mp in local),mp)
            path = _path(mp,goal,parents)
            role,reason = 'connect','route_to_squad_unknown'
        else:
            s['connection_jobs'].pop(mid,None)
        look = None
        if not path:
            m = next(m for m in mice if str(m['id'])==mid)
            facing = m.get('facing','up')
            directions = list(VEC_TO_NAME.values())
            look = directions[(directions.index(facing)+1)%4] if facing in directions else 'up'
        orders[mid] = SquadOrder(path,goal,role,reason,look)
    memory.squad_objectives = {mid:{'role':o.role,'target':list(o.target),'reason':o.reason,
                                    'phase':s['phase'],'action':'assigned'} for mid,o in orders.items()}
    return orders
