from __future__ import annotations

from collections import deque
from typing import Any

if __package__:
    from .geometry import DIRS, DIR_NAMES, _dist, _euclid
else:
    from geometry import DIRS, DIR_NAMES, _dist, _euclid


class MapMemory:
    """Persistent spatial, trap, loot, and squad-tracking state across turns."""

    def __init__(self) -> None:
        self.walls: set[tuple[int, int]] = set()
        self.known: set[tuple[int, int]] = set()
        self.safe_walked: set[tuple[int, int]] = set()
        self.pits: set[tuple[int, int]] = set()
        self.teleports: set[tuple[int, int]] = set()
        self.exit_cells: set[tuple[int, int]] = set()
        self.arena_w: int = 900
        self.arena_h: int = 900
        self.exit_center: tuple[int, int] = (450, 450)
        self.exit_reachable: bool = False
        self.locked_goals: dict[str, tuple[tuple[int, int], int]] = {}
        self.locked_paths: dict[str, tuple[tuple[int, int], list[tuple[int, int]], int]] = {}
        self.recent_pos: dict[str, deque[tuple[int, int]]] = {}
        self.visited_counts: dict[tuple[int, int], int] = {}
        self.frontiers: set[tuple[int, int]] = set()
        self.junctions: set[tuple[int, int]] = set()
        self.ball_lanes: dict[tuple[int, int], int] = {}
        self.tracked_balls: list[dict[str, Any]] = []
        self.bad_goals: dict[tuple[int, int], int] = {}
        self.suspected_pits: dict[tuple[int, int], int] = {}
        self.bad_targets: dict[str, int] = {}
        self.look_dirs: dict[str, int] = {}
        self.remembered_loot: dict[tuple[int, int], str] = {}
        self.spawn_center: tuple[int, int] | None = None
        self.respawn_turn: int = 0
        self.prev_mouse_ids: set[str] = set()
        self.best_r: int = 10**9
        self.best_r_turn: int = 0
        self.mouse_best_r: dict[str, tuple[int, int]] = {}
        self.exit_routes: dict[str, tuple[tuple[int, int], list[tuple[int, int]]]] = {}
        self.squad_state: dict[str, Any] = {}
        self.squad_objectives: dict[str, Any] = {}
        self.strategy_state: dict[str, Any] = {}
        self.branch_plan: dict[str, Any] = {}
        self.tactical_targets: dict[str, Any] = {}
        self.last_new_known_turn: int = 0
        self.recall_cooldown: int = 0
        self.turn: int = 0
        self.last_sent_paths: dict[str, list[tuple[int, int]]] = {}
        self.last_command_turn: int | None = None
        self.last_positions: dict[str, tuple[int, int]] = {}
        self.prev_hps: dict[str, int] = {}

    def remember_trap(self, p: tuple[int, int], kind: str) -> None:
        traps = self.teleports if kind == "teleport" else self.pits
        if p not in traps:
            self.locked_paths.clear()
            self.locked_goals.clear()
        traps.add(p)
        self.known.add(p)
        self.safe_walked.discard(p)
        self.frontiers.discard(p)
        self.remembered_loot.pop(p, None)

    def remember_command(self, command: dict[str, Any], turn: int) -> None:
        self.last_sent_paths = {
            str(action["id"]): [tuple(p) for p in action.get("path", [])]
            for action in command.get("mice", []) if action.get("id")
        }
        self.last_command_turn = turn

    def update(self, state: dict[str, Any]) -> None:
        self.turn = int(state.get("turnNo") or state.get("turn") or (self.turn + 1))
        self._ingest_move_feedback(state)
        self._update_arena_and_exit(state)
        self._detect_respawn(state)
        self._ingest_cells_and_walls(state)
        self._ingest_traps(state)
        self._update_mice_tracking(state)
        self._update_loot_memory(state)
        self._prune_frontiers(state)
        self.last_positions = {
            str(m["id"]): tuple(m["position"]) for m in state.get("mice", []) if m.get("position")
        }

    def _ingest_move_feedback(self, state: dict[str, Any]) -> None:
        for move in state.get("moves") or ():
            mid = str(move.get("mouseId", ""))
            pos = move.get("position")
            if move.get("reason") == "trap" and pos:
                tp = (int(pos[0]), int(pos[1]))
                if move.get("alive") is True:
                    self.remember_trap(tp, "pit")
                elif self.ball_lanes.get(tp, 0) < self.turn:
                    self.bad_goals[tp] = self.turn + 200
                    self.suspected_pits[tp] = self.turn + 250
            elif move.get("reason") == "teleport" and self.last_command_turn == self.turn - 1:
                steps = int(move.get("steps") or 0)
                path = self.last_sent_paths.get(mid, [])
                entrance = path[steps - 1] if 0 < steps <= len(path) else self.last_positions.get(mid) if steps == 0 else None
                if entrance is not None:
                    self.remember_trap(entrance, "teleport")

        if self.last_command_turn is not None and self.turn > self.last_command_turn:
            if self.turn == self.last_command_turn + 1:
                for move in state.get("moves") or ():
                    path = self.last_sent_paths.get(str(move.get("mouseId", "")), [])
                    steps = max(0, int(move.get("steps") or 0))
                    reason = move.get("reason")
                    if reason in ("wall", "spawn", "border") and steps < len(path):
                        blocked = path[steps]
                        self.walls.add(blocked)
                        self.safe_walked.discard(blocked)
                        self.frontiers.discard(blocked)
                        self.remembered_loot.pop(blocked, None)
                        self.locked_paths.clear()
                        self.locked_goals.clear()
                    if reason != 'dead':
                        safe_steps = max(0,steps-1) if reason in ('trap','teleport') else steps
                        self.safe_walked.update(
                            p for p in path[:safe_steps]
                            if p not in self.walls and p not in self.pits and p not in self.teleports
                        )
                        self.known.update(path[:safe_steps])
            self.last_sent_paths.clear()
            self.last_command_turn = None

    def _update_arena_and_exit(self, state: dict[str, Any]) -> None:
        ms = state.get("mapSize") or state.get("arenaSize") or state.get("size")
        if isinstance(ms, (list, tuple)) and len(ms) >= 2:
            self.arena_w, self.arena_h = int(ms[0]), int(ms[1])
            self.exit_center = (self.arena_w // 2, self.arena_h // 2)
        elif isinstance(ms, dict):
            w = ms.get("x") or ms.get("width") or ms.get("w")
            h = ms.get("y") or ms.get("height") or ms.get("h")
            if w and h:
                self.arena_w, self.arena_h = int(w), int(h)
                self.exit_center = (self.arena_w // 2, self.arena_h // 2)

        for ex_key in ("evacuation", "evacuationCells", "exit", "exitCells"):
            evac = state.get(ex_key)
            if isinstance(evac, list) and evac:
                for c in evac:
                    if isinstance(c, (list, tuple)) and len(c) >= 2:
                        self.exit_cells.add((int(c[0]), int(c[1])))
                    elif isinstance(c, dict) and "x" in c and "y" in c:
                        self.exit_cells.add((int(c["x"]), int(c["y"])))
                if self.exit_cells:
                    sx = sum(c[0] for c in self.exit_cells) // len(self.exit_cells)
                    sy = sum(c[1] for c in self.exit_cells) // len(self.exit_cells)
                    self.exit_center = (sx, sy)

    def _seed_spawn_frontiers(self) -> None:
        if self.spawn_center is None:
            return
        sx, sy = self.spawn_center
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                sp = (sx + dx, sy + dy)
                if sp in self.known and sp not in self.walls and sp not in self.pits and sp not in self.teleports:
                    self.frontiers.add(sp)

    def _detect_respawn(self, state: dict[str, Any]) -> None:
        cur_mice = state.get("mice") or ()
        cur_ids = {str(m.get("id", "")) for m in cur_mice if m.get("id")}
        new_ids = cur_ids - self.prev_mouse_ids
        if cur_mice and (not self.prev_mouse_ids or len(new_ids) == len(cur_ids)):
            new_pts = []
            for m in cur_mice:
                pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
                new_pts.append((int(pos[0]), int(pos[1])))
            self.spawn_center = (
                sum(p[0] for p in new_pts) // len(new_pts),
                sum(p[1] for p in new_pts) // len(new_pts),
            )
            self.respawn_turn = self.turn
            self.best_r_turn = self.turn
            self.locked_goals.clear()
            self.locked_paths.clear()
            self._seed_spawn_frontiers()
        else:
            dead_ids = self.prev_mouse_ids - cur_ids
            for old_id in dead_ids:
                self.exit_routes.pop(old_id, None)
                self.locked_goals.pop(old_id, None)
                self.locked_paths.pop(old_id, None)
                self.recent_pos.pop(old_id, None)
                self.last_positions.pop(old_id, None)
                self.prev_hps.pop(old_id, None)
            if new_ids:
                for old_id in list(self.locked_goals):
                    if old_id not in cur_ids:
                        self.locked_goals.pop(old_id, None)
                        self.locked_paths.pop(old_id, None)
                new_pts = []
                for m in cur_mice:
                    if str(m.get("id", "")) in new_ids:
                        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
                        new_pts.append((int(pos[0]), int(pos[1])))
                if new_pts and (self.spawn_center is None or _dist(new_pts[0], self.spawn_center) > 12):
                    self.spawn_center = (
                        sum(p[0] for p in new_pts) // len(new_pts),
                        sum(p[1] for p in new_pts) // len(new_pts),
                    )
                    self.respawn_turn = self.turn
                    self._seed_spawn_frontiers()
        self.prev_mouse_ids = cur_ids

    def _ingest_cells_and_walls(self, state: dict[str, Any]) -> None:
        since_spawn = self.turn - self.respawn_turn
        outer_limit = (_euclid(self.spawn_center, self.exit_center) - 12.0) if self.spawn_center is not None else 1e9
        prev_known = len(self.known)
        for cell in state.get("cells") or ():
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                p = (int(cell[0]), int(cell[1]))
                self.known.add(p)
                if p not in self.walls and p not in self.pits and p not in self.teleports:
                    if since_spawn <= 10 or _euclid(p, self.exit_center) < outer_limit:
                        self.frontiers.add(p)
        if len(self.known) > prev_known:
            self.last_new_known_turn = self.turn

        for cell in state.get("walls") or ():
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                p = (int(cell[0]), int(cell[1]))
                self.walls.add(p)
                self.known.add(p)
                self.frontiers.discard(p)

    def _advance_ball(self, cx: int, cy: int, vx: int, vy: int, steps: int = 6) -> tuple[int, int, int, int, bool]:
        """Simulate a rolling ball for N steps with 180-deg wall bounces."""
        uncertain = False
        for _ in range(steps):
            nx, ny = cx + vx, cy + vy
            if (nx, ny) not in self.known:
                uncertain = True
            if (nx, ny) in self.walls:
                vx, vy = -vx, -vy
                nx, ny = cx + vx, cy + vy
                if (nx, ny) in self.walls:
                    break
            cx, cy = nx, ny
        return cx, cy, vx, vy, uncertain

    def _ingest_traps(self, state: dict[str, Any]) -> None:
        visible_now = {
            (int(cell[0]), int(cell[1]))
            for cell in (state.get("cells") or ())
            if isinstance(cell, (list, tuple)) and len(cell) >= 2
        }
        # Advance previously seen balls to the current turn and drop stale/contradicted tracks
        advanced: list[dict[str, Any]] = []
        for b in self.tracked_balls:
            max_age = 6 if b.get("uncertain") else 14
            if self.turn - b["seen_turn"] > max_age:
                continue
            dt = self.turn - b["sim_turn"]
            cx, cy, vx, vy, unc = b["pos"][0], b["pos"][1], b["vx"], b["vy"], b["uncertain"]
            for _ in range(max(0, min(dt, 6))):
                cx, cy, vx, vy, step_unc = self._advance_ball(cx, cy, vx, vy, steps=6)
                unc = unc or step_unc
            if not unc and (cx, cy) in visible_now:
                # If predicted position is visible now, real trap will refresh it below
                continue
            advanced.append({"pos": (cx, cy), "vx": vx, "vy": vy, "seen_turn": b["seen_turn"], "sim_turn": self.turn, "uncertain": unc})
        self.tracked_balls = advanced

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
                # Replace any existing tracked ball on the same corridor axis nearby
                self.tracked_balls = [
                    tb for tb in self.tracked_balls
                    if not (
                        (vx != 0 and tb["vx"] != 0 and tb["pos"][1] == by and abs(tb["pos"][0] - bx) <= 14)
                        or (vy != 0 and tb["vy"] != 0 and tb["pos"][0] == bx and abs(tb["pos"][1] - by) <= 14)
                    )
                ]
                self.tracked_balls.append({
                    "pos": (bx, by), "vx": vx, "vy": vy,
                    "seen_turn": self.turn, "sim_turn": self.turn, "uncertain": False,
                })

        for trap in state.get("traps") or ():
            if isinstance(trap, dict):
                pos = trap.get("position") or trap.get("pos") or [trap.get("x", 0), trap.get("y", 0)]
                p = (int(pos[0]), int(pos[1]))
                self.known.add(p)
                kind = trap.get("type")
                if kind in ("pit", "teleport"):
                    self.remember_trap(p, kind)
            elif isinstance(trap, (list, tuple)) and len(trap) >= 2:
                p = (int(trap[0]), int(trap[1]))
                self.known.add(p)
                self.remember_trap(p, "pit")

        for ev in state.get("trapEvents") or ():
            if isinstance(ev, dict):
                pos = ev.get("position") or ev.get("pos")
                if ev.get("type") in ("pit", "teleport") and isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    self.remember_trap((int(pos[0]), int(pos[1])), ev["type"])

    def _update_mice_tracking(self, state: dict[str, Any]) -> None:
        for m in state.get("mice") or ():
            pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
            mp = (int(pos[0]), int(pos[1]))
            self.known.add(mp)
            if self.spawn_center is None:
                self.spawn_center = mp
            if mp not in self.pits and mp not in self.teleports:
                self.safe_walked.add(mp)
            r_now = int(_euclid(mp, self.exit_center))
            if r_now < self.best_r - 3:
                self.best_r = r_now
                self.best_r_turn = self.turn
            mid = str(m.get("id", ""))
            hp_now = int(m.get("hp", 100))
            prev_hp = self.prev_hps.get(mid)
            if prev_hp is not None and (hp_now - prev_hp) <= -65:
                # Heavy hit (-75 rolling ball while facing away): avoid re-entering cell briefly
                self.ball_lanes[mp] = max(self.ball_lanes.get(mp, 0), self.turn + 8)
                if mp not in self.walls and mp not in self.pits and mp not in self.teleports:
                    self.suspected_pits[mp] = max(self.suspected_pits.get(mp, 0), self.turn + 12)
            self.prev_hps[mid] = hp_now
            mb_r, _ = self.mouse_best_r.get(mid, (10**9, self.turn))
            if r_now < mb_r - 3 or mid not in self.mouse_best_r:
                self.mouse_best_r[mid] = (r_now, self.turn)
            self.visited_counts[mp] = self.visited_counts.get(mp, 0) + 1
            dq = self.recent_pos.setdefault(mid, deque(maxlen=16))
            dq.append(mp)
            open_n = sum(
                1 for dx, dy in DIRS
                if (mp[0] + dx, mp[1] + dy) in self.known
                and (mp[0] + dx, mp[1] + dy) not in self.walls
                and (mp[0] + dx, mp[1] + dy) not in self.pits
            )
            if open_n >= 3:
                self.junctions.add(mp)

    def _update_loot_memory(self, state: dict[str, Any]) -> None:
        visible_now = {
            (int(cell[0]), int(cell[1]))
            for cell in (state.get("cells") or ())
            if isinstance(cell, (list, tuple)) and len(cell) >= 2
        }
        for lp in [k for k in self.remembered_loot if k in visible_now]:
            self.remembered_loot.pop(lp, None)
        for eq_key in ("equipment", "equip", "items", "loot", "boots", "belts", "armors", "caps"):
            for c in state.get(eq_key) or ():
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    self.remembered_loot[(int(c[0]), int(c[1]))] = "equip"
                elif isinstance(c, dict):
                    pos = c.get("position") or c.get("pos") or ([c["x"], c["y"]] if "x" in c and "y" in c else None)
                    if pos:
                        self.remembered_loot[(int(pos[0]), int(pos[1]))] = "equip"
        for c in state.get("cheese") or ():
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                self.remembered_loot[(int(c[0]), int(c[1]))] = "cheese"
            elif isinstance(c, dict):
                pos = c.get("position") or c.get("pos") or [c.get("x", 0), c.get("y", 0)]
                self.remembered_loot[(int(pos[0]), int(pos[1]))] = "cheese"
        for c in state.get("bags") or ():
            if isinstance(c, dict):
                pos = c.get("position") or c.get("pos")
                if not pos:
                    continue
                if int(c.get("cheese", 0) or 0) > 0:
                    self.remembered_loot[(int(pos[0]), int(pos[1]))] = "cheese"
                elif any(int(c.get(k, 0) or 0) > 0 for k in ("boots", "belt", "armor", "cap", "coins")):
                    self.remembered_loot[(int(pos[0]), int(pos[1]))] = "bag"

    def _prune_frontiers(self, state: dict[str, Any]) -> None:
        for m in state.get("mice") or ():
            pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
            mp = (int(pos[0]), int(pos[1]))
            if mp in self.frontiers:
                self.frontiers.discard(mp)
                self.bad_goals[mp] = self.turn + 200
        if self.frontiers:
            to_drop = [
                f for f in list(self.frontiers)
                if f in self.walls or f in self.pits or f in self.teleports or all(
                    (f[0] + dx, f[1] + dy) in self.known
                    or not (0 <= f[0] + dx < self.arena_w and 0 <= f[1] + dy < self.arena_h)
                    for dx, dy in DIRS
                )
            ]
            for f in to_drop:
                self.frontiers.discard(f)

    def to_snapshot(self, round_id: str) -> dict[str, Any]:
        """Serialize full in-RAM MapMemory state for crash/restart recovery within a round."""
        def _pts(s: set[tuple[int, int]]) -> list[list[int]]:
            return [[p[0], p[1]] for p in s]

        def _pt_map(d: dict[tuple[int, int], Any]) -> list[list[Any]]:
            return [[[k[0], k[1]], v] for k, v in d.items()]

        return {
            "version": 1,
            "round_id": round_id,
            "turn": self.turn,
            "arena_w": self.arena_w,
            "arena_h": self.arena_h,
            "exit_center": [self.exit_center[0], self.exit_center[1]],
            "exit_cells": _pts(self.exit_cells),
            "exit_reachable": self.exit_reachable,
            "walls": _pts(self.walls),
            "known": _pts(self.known),
            "safe_walked": _pts(self.safe_walked),
            "pits": _pts(self.pits),
            "teleports": _pts(self.teleports),
            "frontiers": _pts(self.frontiers),
            "junctions": _pts(self.junctions),
            "suspected_pits": _pt_map(self.suspected_pits),
            "ball_lanes": _pt_map(self.ball_lanes),
            "bad_goals": _pt_map(self.bad_goals),
            "visited_counts": _pt_map(self.visited_counts),
            "remembered_loot": _pt_map(self.remembered_loot),
            "bad_targets": dict(self.bad_targets),
            "look_dirs": dict(self.look_dirs),
            "spawn_center": list(self.spawn_center) if self.spawn_center is not None else None,
            "respawn_turn": self.respawn_turn,
            "prev_mouse_ids": sorted(self.prev_mouse_ids),
            "best_r": self.best_r,
            "best_r_turn": self.best_r_turn,
            "mouse_best_r": {k: [v[0], v[1]] for k, v in self.mouse_best_r.items()},
            "exit_routes": {k: [list(v[0]), [list(p) for p in v[1]]] for k, v in self.exit_routes.items()},
            "squad_state": self.squad_state,
            "squad_objectives": self.squad_objectives,
            "strategy_state": self.strategy_state,
            "last_new_known_turn": self.last_new_known_turn,
            "recall_cooldown": self.recall_cooldown,
            "locked_goals": {k: [[v[0][0], v[0][1]], v[1]] for k, v in self.locked_goals.items()},
            "locked_paths": {
                k: [[v[0][0], v[0][1]], [[p[0], p[1]] for p in v[1]], v[2]]
                for k, v in self.locked_paths.items()
            },
            "recent_pos": {k: [[p[0], p[1]] for p in dq] for k, dq in self.recent_pos.items()},
            "tracked_balls": [
                {**b, "pos": [b["pos"][0], b["pos"][1]]} for b in self.tracked_balls
            ],
            "last_sent_paths": {
                k: [[p[0], p[1]] for p in path] for k, path in self.last_sent_paths.items()
            },
            "last_command_turn": self.last_command_turn,
            "last_positions": {k: [v[0], v[1]] for k, v in self.last_positions.items()},
            "prev_hps": dict(self.prev_hps),
        }

    def load_snapshot(self, snap: dict[str, Any]) -> bool:
        """Restore MapMemory from a snapshot dict produced by to_snapshot."""
        if not isinstance(snap, dict) or snap.get("version") != 1:
            return False

        def _to_set(key: str) -> set[tuple[int, int]]:
            return {(int(p[0]), int(p[1])) for p in (snap.get(key) or ())}

        def _to_pt_dict(key: str) -> dict[tuple[int, int], Any]:
            return {(int(k[0]), int(k[1])): v for k, v in (snap.get(key) or ())}

        self.turn = int(snap.get("turn", 0))
        self.arena_w = int(snap.get("arena_w", 900))
        self.squad_state = dict(snap.get("squad_state") or {})
        self.squad_objectives = dict(snap.get("squad_objectives") or {})
        self.strategy_state = dict(snap.get('strategy_state') or {})
        self.branch_plan = {}
        self.exit_routes = {
            str(k): (tuple(v[0]), [tuple(p) for p in v[1]])
            for k, v in snap.get("exit_routes", {}).items()
        }
        self.arena_h = int(snap.get("arena_h", 900))
        ec = snap.get("exit_center") or [self.arena_w // 2, self.arena_h // 2]
        self.exit_center = (int(ec[0]), int(ec[1]))
        self.exit_cells = _to_set("exit_cells")
        self.exit_reachable = bool(snap.get("exit_reachable", False))
        self.walls = _to_set("walls")
        self.known = _to_set("known")
        self.safe_walked = _to_set("safe_walked")
        self.pits = _to_set("pits")
        self.teleports = _to_set("teleports")
        self.frontiers = _to_set("frontiers")
        self.junctions = _to_set("junctions")
        self.suspected_pits = {k: int(v) for k, v in _to_pt_dict("suspected_pits").items()}
        self.ball_lanes = {k: int(v) for k, v in _to_pt_dict("ball_lanes").items()}
        self.bad_goals = {k: int(v) for k, v in _to_pt_dict("bad_goals").items()}
        self.visited_counts = {k: int(v) for k, v in _to_pt_dict("visited_counts").items()}
        self.remembered_loot = {k: str(v) for k, v in _to_pt_dict("remembered_loot").items()}
        self.bad_targets = {str(k): int(v) for k, v in (snap.get("bad_targets") or {}).items()}
        self.look_dirs = {str(k): int(v) for k, v in (snap.get("look_dirs") or {}).items()}
        sc = snap.get("spawn_center")
        self.spawn_center = (int(sc[0]), int(sc[1])) if sc else None
        self.respawn_turn = int(snap.get("respawn_turn", 0))
        self.prev_mouse_ids = {str(x) for x in (snap.get("prev_mouse_ids") or ())}
        self.best_r = int(snap.get("best_r", 10**9))
        self.best_r_turn = int(snap.get("best_r_turn", 0))
        self.mouse_best_r = {
            str(k): (int(v[0]), int(v[1])) for k, v in (snap.get("mouse_best_r") or {}).items()
        }
        self.last_new_known_turn = int(snap.get("last_new_known_turn", 0))
        self.recall_cooldown = int(snap.get("recall_cooldown", 0))
        self.locked_goals = {
            str(k): ((int(v[0][0]), int(v[0][1])), int(v[1]))
            for k, v in (snap.get("locked_goals") or {}).items()
        }
        self.locked_paths = {
            str(k): ((int(v[0][0]), int(v[0][1])), [(int(p[0]), int(p[1])) for p in v[1]], int(v[2]))
            for k, v in (snap.get("locked_paths") or {}).items()
        }
        self.recent_pos = {
            str(k): deque(((int(p[0]), int(p[1])) for p in pts), maxlen=16)
            for k, pts in (snap.get("recent_pos") or {}).items()
        }
        self.tracked_balls = [
            {
                "pos": (int(b["pos"][0]), int(b["pos"][1])),
                "vx": int(b["vx"]),
                "vy": int(b["vy"]),
                "seen_turn": int(b["seen_turn"]),
                "sim_turn": int(b["sim_turn"]),
                "uncertain": bool(b.get("uncertain", False)),
            }
            for b in (snap.get("tracked_balls") or ())
        ]
        self.last_sent_paths = {
            str(k): [(int(p[0]), int(p[1])) for p in path]
            for k, path in (snap.get("last_sent_paths") or {}).items()
        }
        lct = snap.get("last_command_turn")
        self.last_command_turn = int(lct) if lct is not None else None
        self.last_positions = {
            str(k): (int(v[0]), int(v[1])) for k, v in (snap.get("last_positions") or {}).items()
        }
        self.prev_hps = {str(k): int(v) for k, v in (snap.get("prev_hps") or {}).items()}
        return True
