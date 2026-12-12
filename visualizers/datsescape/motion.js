/* Bounded presentation prediction. Authoritative snapshots are never modified. */
(function (root) {
  "use strict";
  const dirs = {up: [0,-1], down: [0,1], left: [-1,0], right: [1,0]};
  const same = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];
  const distance = (a, b) => Math.abs(a[0]-b[0]) + Math.abs(a[1]-b[1]);
  const valid = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const angle = f => { const d = dirs[f] || [1,0]; return Math.atan2(d[1], d[0]); };
  const observationMaps = new WeakMap();

  function observationMap(previous,frame) {
    let map=observationMaps.get(frame);
    if (!map || map.previousTurn!==previous?.turnNo || map.previousRound!==previous?.roundId) {
      map={previousTurn:previous?.turnNo,previousRound:previous?.roundId,
        walls:new Set([...(previous?.explored_walls||[]),...(previous?.walls||[]),...(frame.explored_walls||[]),...(frame.walls||[])].map(String)),
        floor:new Set([...(previous?.explored_cells||[]),...(previous?.cells||[]),...(frame.explored_cells||[]),...(frame.cells||[])].map(String))};
      observationMaps.set(frame,map);
    }
    return map;
  }

  function gridRoute(start, end, floor, walls, budget) {
    if (same(start,end)) return [start.slice()];
    const queue=[start], parent=new Map([[String(start),null]]), depth=new Map([[String(start),0]]);
    for (let i=0;i<queue.length && i<5000;i++) {
      const p=queue[i];
      if (depth.get(String(p))>=budget) continue;
      for (const [dx,dy] of Object.values(dirs)) {
        const q=[p[0]+dx,p[1]+dy], key=String(q);
        if (parent.has(key) || walls.has(key) || (!same(q,end) && !floor.has(key))) continue;
        parent.set(key,p);depth.set(key,depth.get(String(p))+1);queue.push(q);
        if (same(q,end)) {
          const route=[q];let prev=p;
          while (prev) { route.push(prev);prev=parent.get(String(prev)); }
          return route.reverse();
        }
      }
    }
    return null;
  }

  function observedRoute(previous, frame, mid) {
    if (!previous || previous.roundId!==frame.roundId) return null;
    const before=(previous.mice || []).find(m=>String(m.id)===String(mid));
    const after=(frame.mice || []).find(m=>String(m.id)===String(mid));
    const gap=frame.turnNo-previous.turnNo;
    if (!before || !after || !valid(before.position) || !valid(after.position) || gap<=0 || gap>10) return null;
    const move=(frame.moves || []).find(m=>String(m.mouseId)===String(mid));
    if (move?.reason==='teleport') return null;
    const budget=gap===1 && Number.isFinite(move?.steps) ? move.steps
      : Math.min(100,Math.max(Number(before.speed)||5,Number(after.speed)||5,13)*gap);
    const {floor,walls}=observationMap(previous,frame);
    const action=(previous.bot_command?.mice || []).find(a=>String(a.id)===String(mid));
    let plan=(action?.path || previous.bot_paths?.[mid] || []).slice();
    if (same(plan[0],before.position)) plan.shift();
    if (action?.target) plan.pop();
    const route=[before.position];
    for (const p of plan.slice(0,budget)) {
      if (!valid(p) || distance(route.at(-1),p)!==1 || walls.has(String(p))) break;
      route.push(p);
      if (same(p,after.position)) return route;
    }
    return gridRoute(before.position,after.position,floor,walls,budget);
  }

  function sample(route, fraction, facing, keepFacing = false) {
    let remaining = route.slice(1).reduce((s, p, i) => s + distance(route[i], p), 0)
      * Math.max(0, Math.min(1, fraction));
    for (let i = 1; i < route.length; i++) {
      const a = route[i-1], b = route[i], length = distance(a, b);
      if (remaining < length && length > 0) {
        const t = remaining / length;
        return {pos: [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t],
          angle: keepFacing ? angle(facing) : Math.atan2(b[1]-a[1], b[0]-a[0])};
      }
      remaining -= length;
    }
    const end = route[route.length-1], prev = route[route.length-2];
    return {pos: end, angle: !keepFacing && prev ? Math.atan2(end[1]-prev[1], end[0]-prev[0]) : angle(facing)};
  }

  class BallMemory {
    constructor() { this.reset(); }
    reset() {
      this.tracks = new Map(); this.floor = new Set(); this.walls = new Set();
      this.turn = null; this.roundId = null; this.serial = 0;
    }
    predict(track, turn) {
      if (!track.orbit) {
        const states = [], seen = new Map();
        let p = track.position.slice(), d = dirs[track.facing].slice(), cycle = null;
        while (true) {
          const key = `${p}:${d}`;
          if (seen.has(key)) { cycle = seen.get(key); break; }
          seen.set(key, states.length);
          states.push({p, d});
          let next = [p[0]+d[0], p[1]+d[1]];
          if (this.walls.has(String(next))) {
            d = [-d[0], -d[1]]; next = [p[0]+d[0], p[1]+d[1]];
          }
          if (this.walls.has(String(next)) || !this.floor.has(String(next))) break;
          p = next;
        }
        track.orbit = {states, cycle};
      }
      const {states, cycle} = track.orbit;
      const steps = Math.max(0, (turn-track.turn)*6), whole = Math.floor(steps);
      const at = i => states[i < states.length ? i : cycle === null ? states.length-1
        : cycle + (i-cycle) % (states.length-cycle)];
      const a = at(whole), b = at(whole+1), fraction = steps-whole;
      const dx = b.p[0]-a.p[0], dy = b.p[1]-a.p[1];
      return {pos:[a.p[0]+dx*fraction, a.p[1]+dy*fraction],
        angle: Math.atan2(dy || (dx ? 0 : a.d[1]), dx || (dy ? 0 : a.d[0]))};
    }
    set(frame, reset = false) {
      const turn = Number(frame.turnNo) || 0;
      if (reset || this.roundId !== frame.roundId || (this.turn !== null && turn < this.turn)) this.reset();
      this.roundId = frame.roundId; this.turn = turn;
      for (const p of [...(frame.explored_cells || []), ...(frame.cells || [])]) this.floor.add(String(p));
      for (const p of [...(frame.explored_walls || []), ...(frame.walls || [])]) this.walls.add(String(p));
      for (const track of this.tracks.values()) { track.orbit = null; track.visible = false; }
      const unmatched = new Set(this.tracks.keys());
      for (const ball of frame.traps || []) {
        if (!valid(ball.position) || !dirs[ball.facing] || (ball.type && ball.type !== "ball")) continue;
        let match = null, best = 6.01;
        for (const key of unmatched) {
          const track = this.tracks.get(key), predicted = this.predict(track, turn);
          const horizontal = dirs[track.facing][0] !== 0;
          if (horizontal !== (dirs[ball.facing][0] !== 0)) continue;
          if (horizontal ? track.position[1] !== ball.position[1] : track.position[0] !== ball.position[0]) continue;
          const error = distance(predicted.pos, ball.position);
          if (error < best) { best = error; match = key; }
        }
        const key = match ?? `remembered-ball:${this.serial++}`;
        unmatched.delete(key);
        this.tracks.set(key, {...ball, position:ball.position.slice(), turn, visible:true, orbit:null});
        this.floor.add(String(ball.position));
      }
      const visibleFloor = new Set((frame.cells || []).map(String));
      for (const key of unmatched) {
        const track = this.tracks.get(key), p = this.predict(track, turn).pos;
        if (visibleFloor.has(String(p))) this.tracks.delete(key);
      }
    }
    poses(turn = this.turn) {
      return [...this.tracks.entries()].map(([key, track]) => ({...track, key,
        inferred:!track.visible, pose:this.predict(track, turn)}));
    }
  }

  class LiveMotion {
    constructor() { this.reset(); }
    reset() { this.tracks = new Map(); this.frame = null; this.started = 0; this.duration = 1500; this.tickMs = 1500; this.balls = new BallMemory(); }
    ballsAt(now) {
      return this.balls.poses((Number(this.frame?.turnNo) || 0) + Math.max(0, now-this.started)/this.tickMs);
    }
    pose(key, now) {
      const t = this.tracks.get(key);
      if (!t) return null;
      const elapsed = Math.max(0, now-this.started);
      if (t.correction && elapsed < t.correctionMs) return sample(t.correction, elapsed/t.correctionMs, t.facing);
      return sample(t.route, (elapsed-(t.correction ? t.correctionMs : 0))/t.duration, t.facing, t.dash);
    }
    set(frame, now, reset = false) {
      const previous = !reset && this.frame && this.frame.roundId === frame.roundId ? this.frame : null;
      const oldTracks = previous ? this.tracks : new Map();
      const oldPoses = new Map([...oldTracks.keys()].map(k => [k, this.pose(k, now)]));
      const gap = previous ? frame.turnNo-previous.turnNo : 0;
      const inferred = gap > 0 ? (now-this.started)/gap : 1500;
      if (!previous || gap < 0) this.tickMs = 1500;
      else if (gap > 0 && inferred >= 900 && inferred <= 5000) this.tickMs = this.tickMs*0.75 + inferred*0.25;
      this.balls.set(frame, !previous);
      const hint=Number(frame.bot_tick_ms);
      if (hint>=900 && hint<=5000) this.tickMs=hint;
      this.duration = Math.max(900, Math.min(5000,this.tickMs));
      const walls = new Set([...(frame.explored_walls || []), ...(frame.walls || [])].map(String));
      const floor = new Set([...(frame.explored_cells || []), ...(frame.cells || [])].map(String));
      const traps = new Set((frame.known_static_traps || []).filter(t => t.active).map(t => String(t.position)));
      const tracks = new Map();
      const add = (key, entity, path, dash = false, stopAtTrap = true, budget = path.length) => {
        const route = [entity.position.slice()];
        for (const p of path) {
          if (!valid(p) || distance(route[route.length-1], p) !== 1 || walls.has(String(p))) break;
          route.push(p.slice());
          if (stopAtTrap && traps.has(String(p))) break;
        }
        const old = oldPoses.get(key)?.pos;
        // Never glide a correction diagonally through maze corners or across teleports.
        const teleported = key.startsWith("mouse:") && (frame.moves || []).some(m =>
          `mouse:${m.mouseId}` === key && m.reason === "teleport");
        let correction = key.startsWith("enemy:") && gap === 1 && old && distance(old, route[0]) > 0 && distance(old, route[0]) <= 1
          && (old[0] === route[0][0] || old[1] === route[0][1]) ? [old, route[0]] : null;
        let correctionMs=100;
        if (key.startsWith('mouse:') && !teleported && old && gap>0 && gap<=10 && distance(old,route[0])>0) {
          const actual=observedRoute(previous,frame,String(entity.id));
          if (actual) {
            let suffix=null;
            for (let i=0;i<actual.length-1;i++) {
              const a=actual[i],b=actual[i+1];
              if (Math.abs(distance(a,old)+distance(old,b)-distance(a,b))<1e-6) {
                suffix=[old,...actual.slice(i+1)];break;
              }
            }
            if (!suffix) {
              const geometry=observationMap(previous,frame);
              const anchors=old[0]===Math.round(old[0]) ? [[old[0],Math.floor(old[1])],[old[0],Math.ceil(old[1])]]
                : old[1]===Math.round(old[1]) ? [[Math.floor(old[0]),old[1]],[Math.ceil(old[0]),old[1]]] : [];
              let bestLength=Infinity;
              for (const anchor of anchors) {
                if (geometry.walls.has(String(anchor)) || !geometry.floor.has(String(anchor))) continue;
                const candidate=gridRoute(anchor,route[0],geometry.floor,geometry.walls,Math.min(100,actual.length+13));
                const length=candidate ? candidate.length+distance(old,anchor) : Infinity;
                if (length<bestLength) {suffix=same(old,anchor) ? candidate : [old,...candidate];bestLength=length;}
              }
            }
            if (suffix) {
              correction=suffix;
              correctionMs=path.length ? Math.min(400,this.duration*0.25) : Math.min(50000,this.duration*gap);
            }
          }
        }
        const travelFraction = budget > 0 ? (route.length-1)/budget : 1;
        tracks.set(key, {route, correction, correctionMs,duration: Math.max(1, (this.duration-(correction ? correctionMs : 0))*travelFraction),
          facing: entity.facing, dash});
      };
      const command = frame.bot_command;
      const actions = new Map((command?.mice || []).map(a => [String(a.id), a]));
      for (const m of frame.mice || []) {
        if (!valid(m.position)) continue;
        const action = actions.get(String(m.id));
        let path = [];
        let dash = false;
        if (frame.bot_command_accepted === true && command && !command.recall) {
          path = (action?.path || []).slice(); dash = !!action?.target;
          if (same(path[0], m.position)) path.shift();
          if (dash) path.pop();
        }
        add(`mouse:${m.id}`, m, path, dash);
      }
      const oldEnemies = new Map((previous?.enemy || []).map(e => [String(e.id), e]));
      for (const e of frame.enemy || []) {
        if (!valid(e.position)) continue;
        const old = oldEnemies.get(String(e.id));
        const moved = old ? distance(old.position, e.position) : (e.walked || []).length;
        let p = e.position.slice();
        const path = [], d = dirs[e.facing];
        const budget = Math.min(Number(e.speed) || 5, moved);
        for (let i = 0; d && i < budget; i++) {
          const next = [p[0]+d[0], p[1]+d[1]];
          if (!floor.has(String(next)) || walls.has(String(next))) break;
          path.push(next); p = next;
        }
        add(`enemy:${e.id}`, e, path, false, true, budget);
      }
      for (const [i, ball] of (frame.traps || []).entries()) {
        if (!valid(ball.position) || (ball.type && ball.type !== "ball")) continue;
        let p = ball.position.slice(), d = dirs[ball.facing]?.slice();
        const path = [];
        for (let step = 0; d && step < 6; step++) {
          let next = [p[0]+d[0], p[1]+d[1]];
          if (walls.has(String(next))) { d = [-d[0], -d[1]]; next = [p[0]+d[0], p[1]+d[1]]; }
          if (!floor.has(String(next)) || walls.has(String(next))) break;
          path.push(next); p = next;
        }
        // The API has no stable ball IDs. Do not join unrelated trajectories by array index.
        add(`ball:${i}`, ball, path, false, false, 6);
      }
      this.tracks = tracks; this.frame = frame; this.started = now;
    }
  }
  root.DatsEscapeMotion = {LiveMotion, BallMemory, sample, observedRoute};
  if (typeof module !== "undefined") module.exports = root.DatsEscapeMotion;
})(globalThis);
