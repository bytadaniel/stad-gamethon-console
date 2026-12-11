/* Bounded presentation prediction. Authoritative snapshots are never modified. */
(function (root) {
  "use strict";
  const dirs = {up: [0,-1], down: [0,1], left: [-1,0], right: [1,0]};
  const same = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];
  const distance = (a, b) => Math.abs(a[0]-b[0]) + Math.abs(a[1]-b[1]);
  const valid = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const angle = f => { const d = dirs[f] || [1,0]; return Math.atan2(d[1], d[0]); };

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

  class LiveMotion {
    constructor() { this.reset(); }
    reset() { this.tracks = new Map(); this.frame = null; this.started = 0; this.duration = 1333; }
    pose(key, now) {
      const t = this.tracks.get(key);
      if (!t) return null;
      const elapsed = Math.max(0, now-this.started);
      if (t.correction && elapsed < 100) return sample(t.correction, elapsed/100, t.facing, true);
      return sample(t.route, (elapsed-(t.correction ? 100 : 0))/t.duration, t.facing, t.dash);
    }
    set(frame, now, reset = false) {
      const previous = !reset && this.frame && this.frame.roundId === frame.roundId ? this.frame : null;
      const oldTracks = previous ? this.tracks : new Map();
      const oldPoses = new Map([...oldTracks.keys()].map(k => [k, this.pose(k, now)]));
      const gap = previous ? frame.turnNo-previous.turnNo : 0;
      const inferred = gap > 0 ? (now-this.started)/gap : 1333;
      const remaining = Number(frame.nextTurnIn)*1000;
      this.duration = Math.max(100, Math.min(5000, remaining > 0 ? remaining : inferred));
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
        const correction = !key.startsWith("ball:") && !teleported && gap === 1 && old && distance(old, route[0]) > 0 && distance(old, route[0]) <= 1
          && (old[0] === route[0][0] || old[1] === route[0][1]) ? [old, route[0]] : null;
        const travelFraction = budget > 0 ? (route.length-1)/budget : 1;
        tracks.set(key, {route, correction, duration: Math.max(1, (this.duration-(correction ? 100 : 0))*travelFraction),
          facing: entity.facing, dash});
      };
      const command = frame.bot_command;
      const actions = new Map((command?.mice || []).map(a => [String(a.id), a]));
      for (const m of frame.mice || []) {
        if (!valid(m.position)) continue;
        const action = actions.get(String(m.id));
        let path = [];
        let dash = false;
        if (frame.bot_command_accepted !== false && !command?.recall) {
          if (command) { path = (action?.path || []).slice(); dash = !!action?.target; }
          else {
            path = (frame.bot_paths?.[m.id] || []).slice();
            const end = path[path.length-1];
            dash = (frame.enemy || []).some(e => same(e.position, end));
          }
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
  root.DatsEscapeMotion = {LiveMotion, sample};
  if (typeof module !== "undefined") module.exports = root.DatsEscapeMotion;
})(globalThis);
