"""Persistent exit hypotheses and a shared leading branch above local tactics."""
from __future__ import annotations

if __package__:
    from .geometry import DIRS, VEC_TO_NAME, _dist
    from .pathfinding import _astar
    from .squad import SquadOrder, _tree, _path, _same_branch
else:
    from geometry import DIRS, VEC_TO_NAME, _dist
    from pathfinding import _astar
    from squad import SquadOrder, _tree, _path, _same_branch


def corners(points):
    """Lossless compression of orthogonal paths: keep turns and endpoints."""
    if len(points)<3:
        return [list(p) for p in points]
    result=[points[0]]
    for a,b,c in zip(points,points[1:],points[2:]):
        if (b[0]-a[0],b[1]-a[1]) != (c[0]-b[0],c[1]-b[1]):
            result.append(b)
    result.append(points[-1])
    return [list(p) for p in result]


def _exploration_recovery(state, leader, positions, memory, blocked, required):
    """Keep one concrete fog boundary until inspected; don't chase a partial A*."""
    floor = memory.known-blocked
    origin = positions[leader]
    def unknown(p):
        return sorted((p[0]+dx,p[1]+dy) for dx,dy in DIRS
                      if 0<=p[0]+dx<memory.arena_w and 0<=p[1]+dy<memory.arena_h
                      and (p[0]+dx,p[1]+dy) not in memory.known)
    def signature(p):
        return [list(q) for q in unknown(p)]
    failed = state.setdefault('inspected_frontiers',{})
    job = state.get('recovery')
    if not job and not required:
        return None
    distance,parent = _tree(origin,floor,len(floor))
    if job:
        target = tuple(job['target'])
        remaining = distance.get(target)
        if remaining is None or not unknown(target):
            state.pop('recovery',None);job = None
        elif remaining < job.get('remaining',10**9):
            job.update(remaining=remaining,progress_turn=memory.turn)
        elif memory.turn-job.get('progress_turn',memory.turn)>=16:
            failed[str(target)] = signature(target)
            state.pop('recovery',None);job = None
    if not job and required:
        candidates = [p for p in distance if unknown(p) and failed.get(str(p))!=signature(p)]
        if candidates:
            target = min(candidates,key=lambda p:(distance[p]+1.4*_dist(p,memory.exit_center),distance[p],p))
            job = {'target':list(target),'remaining':distance[target],
                   'progress_turn':memory.turn,'looked':[],'signature':signature(target)}
            state['recovery'] = job
    if not job:
        return None
    target = tuple(job['target']);path = _path(origin,target,parent)
    look = None
    if origin == target:
        if job.get('signature')!=signature(target):
            job.update(signature=signature(target),looked=[])
        options = [VEC_TO_NAME[(q[0]-origin[0],q[1]-origin[1])] for q in unknown(target)]
        look = next((d for d in options if d not in job['looked']),None)
        if look is None:
            failed[str(target)] = signature(target)
            state.pop('recovery',None)
            return _exploration_recovery(state,leader,positions,memory,blocked,True)
        job['looked'].append(look)
    return path,target,look


def plan_hot_branch(mice,memory,danger,ball_danger):
    memory.branch_plan={}
    if not mice or memory.turn-memory.respawn_turn<=6:
        return {}
    state=memory.strategy_state
    positions={str(m['id']):tuple(m['position']) for m in mice}
    by_id={str(m['id']):m for m in mice}
    if not state or state.get('respawn_turn')!=memory.respawn_turn:
        root=min(positions.values(),key=lambda p:sum(_dist(p,q) for q in positions.values()))
        state={'root':list(root),'respawn_turn':memory.respawn_turn,'routes':{},
               'trunk_hot':None,'trunk_safe_count':-1}
        memory.strategy_state=state
    if state.get('version') != 2:
        state.update(version=2,routes={})
    routes=state.setdefault('routes',{})
    for key in list(routes):
        if ':' in key and key.split(':',1)[1] not in positions:
            del routes[key]
    blocked=memory.walls|memory.pits|memory.teleports|{p for p,u in memory.suspected_pits.items() if u>memory.turn}

    def exit_goal(p):
        return min(memory.exit_cells,key=lambda g:_dist(g,p)) if memory.exit_cells else memory.exit_center

    def hypothesis(key,start,goal):
        if start==goal:
            return []
        cached=routes.get(key,{})
        geometry=(len(memory.known),len(memory.walls),len(memory.pits),len(memory.teleports))
        path=[tuple(p) for p in cached.get('path',[])] if cached.get('goal')==list(goal) else []
        if start in path:
            path=path[path.index(start)+1:]
        # A partial route is a search diagnostic, not a cheap exit route.
        # Keep valid complete routes across observations and tactical detours.
        if not path or path[-1]!=goal or _dist(start,path[0])!=1 or any(p in blocked for p in path):
            path=_astar(start,goal,memory,set(),set(),max_expansions=5000,
                        heuristic_weight=2.8,strategic=True)
            if path and path[-1]!=goal:
                path=_astar(start,goal,memory,set(),set(),max_expansions=25000,
                            heuristic_weight=2.8,strategic=True)
            if path and path[-1]!=goal:
                path=[]
            cached={'planned_turn':memory.turn,'geometry':list(geometry)}
        routes[key]={**cached,'goal':list(goal),'path':[list(p) for p in path]}
        return path

    def score(path,start,goal):
        if not path:
            return 0 if start==goal else float('inf')
        return sum(1 if p in memory.known else 1.4 for p in path)+_dist(path[-1],goal)*1.4

    center_paths={mid:hypothesis('center:'+mid,p,exit_goal(p)) for mid,p in positions.items()}
    scores={mid:score(center_paths[mid],p,exit_goal(p)) for mid,p in positions.items()}
    viable=[mid for mid in positions if scores[mid]!=float('inf') and positions[mid] not in blocked]
    no_route = not viable
    if no_route:
        viable = list(positions)
    best=min(viable,key=lambda mid:(scores[mid],mid))
    hot=tuple(state.get('hot',positions[best]))
    if hot in blocked:
        hot=positions[best]
    hot_path=hypothesis('hot',hot,exit_goal(hot))
    hot_score=score(hot_path,hot,exit_goal(hot))
    if scores[best]+4<=hot_score or hot_score==float('inf'):
        hot=positions[best]
        hot_path=hypothesis('hot',hot,exit_goal(hot))
        hot_score=score(hot_path,hot,exit_goal(hot))
    state['hot']=list(hot)

    def healthy(mid):
        m=by_id[mid]
        return (int(m.get('hp',100))>50 or int((m.get('equipment')or{}).get('cap',0))>0
                or int((m.get('pocket')or{}).get('cheese',0))>0)

    near=[]
    for mid in viable:
        if _dist(positions[mid],hot)>12 or scores[mid]>hot_score+16:
            continue
        known=_astar(positions[mid],hot,memory,set(),set(),max_expansions=400,known_only=True)
        if positions[mid]==hot or (known and known[-1]==hot and len(known)<=12):
            near.append(mid)
    leader=min(near or viable,key=lambda mid:(not healthy(mid),scores[mid],mid))
    old_leader=state.get('leader')
    if old_leader in near and healthy(old_leader) and scores[old_leader]<=scores[leader]+4:
        leader=old_leader
    state['leader']=leader

    geometry = [len(memory.known),len(memory.walls),len(memory.pits),len(memory.teleports)]
    progress = state.setdefault('progress',{})
    best_remaining = min(scores.values())
    previous_best = progress.get('best')
    if progress.get('geometry')!=geometry or (previous_best is not None and best_remaining < previous_best-1):
        progress.update(geometry=geometry,best=best_remaining if not no_route else None,turn=memory.turn)
    stalled = memory.turn-progress.get('turn',memory.turn)>=16
    recovery = _exploration_recovery(state,leader,positions,memory,blocked,no_route or stalled)
    if recovery:
        hot = positions[leader]
        state['hot'] = list(hot)

    joins={mid:hypothesis('join:'+mid,p,hot) for mid,p in positions.items()}
    alternatives=[]
    for mid,p in positions.items():
        if recovery or mid==leader or not healthy(mid):
            continue
        join_cost=score(joins[mid],p,hot)+hot_score
        if scores[mid]+8<join_cost:
            alternatives.append((join_cost-scores[mid],mid))
    alternative_ids=set()
    alternative_paths=[]
    for _,mid in sorted(alternatives,reverse=True):
        probe=center_paths[mid][:20]
        if any(_same_branch(probe,other,memory.known-blocked) for other in alternative_paths):
            continue
        alternative_ids.add(mid);alternative_paths.append(probe)
        if len(alternative_ids)>=max(1,len(mice)//3):
            break
    orders,hypotheses={},{}
    for mid,p in positions.items():
        advance=mid==leader or mid in alternative_ids
        path=center_paths[mid] if advance else joins[mid]
        target=exit_goal(p) if advance else hot
        role='hot_leader' if mid==leader else 'alternative' if advance else 'join_hot'
        recovery_look = None
        if recovery and mid==leader:
            path,target,recovery_look = recovery
        if not path and p!=target:
            continue
        prefix=[]
        for q in path:
            if q not in memory.known or q in blocked:
                break
            prefix.append(q)
        reason='extend_hot_branch' if mid==leader else 'test_better_exit_route' if advance else 'connect_to_hot_branch'
        if recovery and mid==leader:
            reason='inspect_unresolved_branch'
        verified_only=False
        # A fragile follower does not become the first trap scout simply
        # because it happens to stand a few cells ahead of a healthy leader.
        if not healthy(mid) and healthy(leader) and _dist(p,positions[leader])<=60:
            nearby=_astar(p,positions[leader],memory,set(),set(),max_expansions=1000,known_only=True)
            if p==positions[leader] or (nearby and nearby[-1]==positions[leader] and len(nearby)<=60):
                verified_only=True
                safe=[]
                for q in prefix:
                    if q not in memory.safe_walked:
                        break
                    safe.append(q)
                if len(safe)<len(prefix) or (p==hot and mid!=leader):
                    prefix=safe;role='protected';reason='healthy_scout_first'
        look=recovery_look
        if not prefix and path and role!='protected':
            look=VEC_TO_NAME.get((path[0][0]-p[0],path[0][1]-p[1]))
        orders[mid]=SquadOrder(prefix,target,role,reason,look,verified_only)
        hypotheses[mid]={'center':corners([p]+center_paths[mid]),'join':corners([p]+joins[mid]),
                         'selected':role,'center_complete':p==exit_goal(p) or bool(center_paths[mid] and center_paths[mid][-1]==exit_goal(p))}
        memory.squad_objectives[mid]={'role':role,'target':list(target),'reason':reason,
                                     'phase':'evacuate' if memory.exit_cells else 'advance','action':'assigned'}

    root=tuple(state['root'])
    traversed=memory.safe_walked-blocked
    if state.get('trunk_hot')!=list(hot) or state.get('trunk_safe_count')!=len(traversed) or any(tuple(p) in blocked for p in state.get('trunk',[])):
        _,parent=_tree(root,traversed,len(traversed))
        trunk=_path(root,hot,parent)
        state['trunk']=[list(p) for p in ([root]+trunk if trunk or root==hot else [hot])]
        state['trunk_hot']=list(hot)
        state['trunk_safe_count']=len(traversed)
    trunk=[tuple(p) for p in state.get('trunk',[])]
    display_path = recovery[0] if recovery else hot_path
    backtracking=bool(display_path and display_path[0] in trunk[:-1])
    memory.branch_plan={'phase':'evacuate' if memory.exit_cells else 'advance',
                        'goal':list(hot),'anchor':list(root),'destination':list(memory.exit_center),
                        'mission':'evacuate_squad','members':sorted(positions),'leader':leader,
                        'reason':'exploration_recovery' if recovery else 'backtracking_to_junction' if backtracking else 'hot_branch',
                        'recovery_target':list(recovery[1]) if recovery else None,
                        'remaining_estimate':round(hot_score,1) if hot_score!=float('inf') else None,
                        'trunk':corners(trunk),'continuation':corners([hot]+display_path),
                        'continuation_complete':hot==exit_goal(hot) or bool(display_path and display_path[-1]==exit_goal(hot)),
                        'hypotheses':hypotheses}
    return orders
