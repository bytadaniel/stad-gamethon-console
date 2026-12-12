"""Sparse map/loot history and a schematic graph of observed corridors."""
from __future__ import annotations

from bisect import bisect_left
from collections import deque

DIR4 = ((1,0),(-1,0),(0,1),(0,-1))
DIR8 = ((0,-1),(1,-1),(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1))
LOOT_FIELDS = ('coins','cheese','bags','boots','belts','armors','caps','equipment','equip','items','loot')


def loot_at(frame):
    result = {}
    for kind in LOOT_FIELDS:
        for item in frame.get(kind) or ():
            pos = item.get('position') if isinstance(item,dict) else item
            if not isinstance(pos,(list,tuple)) or len(pos)<2:
                continue
            p = (int(pos[0]),int(pos[1]))
            record = {'kind':kind,'position':list(p)}
            if isinstance(item,dict):
                record['details'] = dict(item)
            elif len(item)>2:
                record['amount'] = item[2]
            result.setdefault(p,[]).append(record)
    return result


class MapHistory:
    def __init__(self):
        self.frames = []

    def observe(self,frame,index):
        rid = frame.get('roundId',self.frames[-1]['round'] if self.frames else None)
        if not self.frames or self.frames[-1]['round'] != rid:
            segment = {'round':rid,'floor':{},'walls':{},'loot':{},'active':{},'topology':{}}
        else:
            segment = self.frames[-1]
        self.frames.append(segment)
        visible = {tuple(p[:2]) for p in frame.get('cells',[]) if isinstance(p,(list,tuple)) and len(p)>=2}
        footprints = {tuple(m['position']) for m in frame.get('mice',[]) if m.get('position')}
        if segment.get('command_turn') == frame.get('turnNo',0)-1:
            for move in frame.get('moves') or ():
                path = segment.get('paths',{}).get(str(move.get('mouseId')),[])
                if move.get('reason') != 'dead':
                    footprints.update(tuple(p) for p in path[:max(0,int(move.get('steps') or 0))])
        segment['command_turn'] = frame.get('turnNo') if frame.get('bot_command_accepted') is not False else None
        segment['paths'] = {str(a['id']):a.get('path',[]) for a in (frame.get('bot_command') or {}).get('mice',[]) if a.get('id')}
        for p in visible | footprints:
            segment['floor'].setdefault(p,index)
        for p in frame.get('walls',[]):
            if isinstance(p,(list,tuple)) and len(p)>=2:
                segment['walls'].setdefault(tuple(p[:2]),index)
        current = loot_at(frame)
        updates = {p:[] for p in segment['active'] if p in visible and p not in current}
        updates.update(current)
        for p,items in updates.items():
            items = [{**item,'last_seen_turn':frame.get('turnNo',index)} for item in items]
            segment['loot'].setdefault(p,[]).append((index,items))
            if items:
                segment['active'][p] = items
            else:
                segment['active'].pop(p,None)

    def view(self,index,size=None):
        segment = self.frames[index]
        floor = {p for p,seen in segment['floor'].items() if seen<=index}
        walls = {p for p,seen in segment['walls'].items() if seen<=index}
        remembered = []
        for versions in segment['loot'].values():
            offset = bisect_left(versions,(index+1,))-1
            if offset>=0:
                seen,items = versions[offset]
                remembered.extend({**item,'visible':seen==index} for item in items)
        cache_key = (len(floor),len(walls),tuple(size) if isinstance(size,list) else None)
        cache = segment['topology']
        if cache_key not in cache:
            cache[cache_key] = corridor_graph(floor-walls,walls,size)
            if len(cache)>3:
                del cache[next(iter(cache))]
        return {'explored_cells':[list(p) for p in floor],
                'explored_walls':[list(p) for p in walls],
                'remembered_loot':remembered,'passage_topology':cache[cache_key]}


def corridor_graph(floor,walls,size=None):
    """Thin wide passages, then compress chains between junctions/endpoints."""
    floor = set(floor)-walls
    pixels = set(floor)
    for _ in range(32):
        changed = False
        for step in (0,1):
            remove = []
            for x,y in pixels:
                n = [int((x+dx,y+dy) in pixels) for dx,dy in DIR8]
                count = sum(n)
                if count<2 or count>6 or sum(n[i]==0 and n[(i+1)%8]==1 for i in range(8))!=1:
                    continue
                if step==0:
                    keep = n[0]*n[2]*n[4] or n[2]*n[4]*n[6]
                else:
                    keep = n[0]*n[2]*n[6] or n[0]*n[4]*n[6]
                if not keep:
                    remove.append((x,y))
            if remove:
                pixels.difference_update(remove)
                changed = True
        if not changed:
            break
    # Give every physical 4-connected floor component a skeleton seed. A
    # synchronous thinning pass may erase a small room entirely.
    component = {}
    component_count = 0
    for start in sorted(floor):
        if start in component:
            continue
        queue = deque([start]);component[start] = component_count;members = []
        while queue:
            p = queue.popleft();members.append(p)
            for dx,dy in DIR4:
                q = (p[0]+dx,p[1]+dy)
                if q in floor and q not in component:
                    component[q] = component_count;queue.append(q)
        if not any(p in pixels for p in members):
            pixels.add(start)
        component_count += 1

    # Expand diagonal skeleton links into real orthogonal floor steps. Keep
    # loops, but never draw a diagonal across the corner of two walls.
    for x,y in sorted(pixels):
        for dx,dy in ((1,1),(1,-1)):
            if (x+dx,y+dy) not in pixels:
                continue
            bridges = sorted({(x+dx,y),(x,y+dy)} & floor)
            if bridges and not any(p in pixels for p in bridges):
                pixels.add(bridges[0])

    parent = {p:p for p in pixels}
    def root(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]];p = parent[p]
        return p
    def union(a,b):
        a,b = root(a),root(b)
        if a == b:
            return False
        parent[b] = a
        return True
    for x,y in pixels:
        for dx,dy in DIR4:
            q = (x+dx,y+dy)
            if q in pixels:
                union((x,y),q)

    # Multi-source flood over original floor repairs every split introduced
    # by thinning. DSU adds only needed connections, along confirmed floor.
    owner = {p:p for p in pixels};back = {};queue = deque(sorted(pixels))
    while queue:
        p = queue.popleft()
        for dx,dy in DIR4:
            q = (p[0]+dx,p[1]+dy)
            if q not in floor:
                continue
            if q not in owner:
                owner[q] = owner[p];back[q] = p;queue.append(q)
            elif union(owner[p],owner[q]):
                for end in (p,q):
                    pixels.add(end)
                    while end in back:
                        end = back[end];pixels.add(end)

    graph = {p:sorted((p[0]+dx,p[1]+dy) for dx,dy in DIR4
                      if (p[0]+dx,p[1]+dy) in pixels) for p in pixels}
    # Map the entire original boundary onto its axis. A side doorway or a
    # large chamber's fog boundary must not disappear during thinning.
    owner = {p:p for p in pixels};queue = deque(sorted(pixels))
    frontier_nodes = set()
    while queue:
        p = queue.popleft()
        for dx,dy in DIR4:
            q = (p[0]+dx,p[1]+dy)
            if size and len(size)>=2 and not (0<=q[0]<size[0] and 0<=q[1]<size[1]):
                continue
            if q not in floor and q not in walls:
                frontier_nodes.add(owner[p])
            elif q in floor and q not in owner:
                owner[q] = owner[p];queue.append(q)

    nodes = {p for p,n in graph.items() if len(n)!=2 or
             any((p in frontier_nodes)!=(q in frontier_nodes) for q in n)}
    visited,edges = set(),[]
    for start in sorted(nodes)+sorted(pixels-nodes):
        if not graph[start]:
            edges.append({'kind':'unexplored' if start in frontier_nodes else 'dead_end',
                          'points':[list(start)],'component':component[start]})
        for nxt in graph[start]:
            key = frozenset((start,nxt))
            if key in visited:
                continue
            path = [start,nxt];visited.add(key);previous,current = start,nxt
            while current not in nodes and current!=start:
                following = next((p for p in graph[current] if p!=previous),None)
                if following is None:
                    break
                key = frozenset((current,following))
                if key in visited:
                    break
                visited.add(key);path.append(following);previous,current = current,following
            kind = ('unexplored' if any(p in frontier_nodes for p in path) else
                    'dead_end' if any(len(graph[p])<=1 for p in (start,current)) else 'known')
            edges.append({'kind':kind,'points':[list(p) for p in path],
                          'component':component[start]})
    return {'edges':edges,'junctions':[list(p) for p in sorted(nodes) if len(graph[p])>=3],
            'components':component_count,
            'counts':{kind:sum(e['kind']==kind for e in edges) for kind in ('known','dead_end','unexplored')}}
