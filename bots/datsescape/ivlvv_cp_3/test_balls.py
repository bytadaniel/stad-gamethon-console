from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import balls  # noqa: E402
import config as cfg  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402

FIXTURE = BOT_DIR / "fixtures" / "balls_test4_t540_576.jsonl"


def _mouse(mid: str, pos: list[int], coins: int = 2) -> dict:
    return {"id": mid, "position": pos, "facing": "up", "speed": 5, "hp": 100,
            "pocket": {"coins": coins, "cheese": 0}}


class _FlagsOn(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = cfg.flags_dict()
        cfg.configure("ball_rails=1")

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(cfg.FLAGS, k, v)


class BallMotionTests(unittest.TestCase):
    def test_bounce_folds_remaining_steps(self) -> None:
        walls = {(0, 0), (10, 0)}
        cells, nd = balls.simulate((8, 0), (1, 0), 6, walls)
        self.assertEqual(cells, [(8, 0), (9, 0), (8, 0), (7, 0), (6, 0), (5, 0), (4, 0)])
        self.assertEqual(nd, (-1, 0))
        # индексная модель на отрезке 1..9 (L=9) даёт то же
        self.assertEqual(balls.sweep_indices(7, 1, 9, 0, 6), [7, 8, 7, 6, 5, 4, 3])

    def test_periodic_prediction_many_turns(self) -> None:
        walls = {(0, 0), (10, 0)}
        cells = {(x, 0) for x in range(1, 10)}
        lane = balls.lane_bounds(0, 0, 3, walls, cells)
        self.assertEqual((lane.lo, lane.hi, lane.closed), (1, 9, True))
        tr = balls.Track(0, 0, 3, 1, 100, lane)
        pos, d = (3, 0), (1, 0)
        for turn in range(101, 160):
            path, d = balls.simulate(pos, d, 6, walls)
            pos = path[-1]
            self.assertEqual(tr.predict(turn, walls), (pos[0], d[0]), turn)

    def test_open_lane_unknown_end(self) -> None:
        lane = balls.lane_bounds(0, 0, 3, {(0, 0)}, {(x, 0) for x in range(1, 8)})
        self.assertFalse(lane.closed)
        self.assertEqual(lane.hi, 7 + balls.OPEN_EXT)


class RailDetectorTests(unittest.TestCase):
    def test_one_wide_corridor_incremental(self) -> None:
        bt = balls.BallTracker("r")
        cells = {(x, 5) for x in range(0, 12)}
        walls = {(x, 4) for x in range(0, 12)} | {(x, 6) for x in range(0, 5)}
        bt.update_rails(cells | walls, walls, cells)
        self.assertEqual(bt.rails, set())  # пока 1-широкий участок короче K
        more = {(x, 6) for x in range(5, 12)}
        walls |= more
        bt.update_rails(more, walls, cells)
        self.assertEqual(bt.rails, cells)
        # стена посреди -> оба куска короче K
        walls.add((6, 5))
        cells.discard((6, 5))
        bt.update_rails({(6, 5)}, walls, cells)
        self.assertEqual(bt.rails, set())


class ReplaySliceTests(unittest.TestCase):
    def test_prediction_matches_real_replay(self) -> None:
        mem = MapMemory()
        pairs = hits = swept = 0
        prev_hard: set = set()
        prev_turn = None
        for line in FIXTURE.read_text().splitlines():
            st = json.loads(line)
            st["mice"] = []
            mem.update(st)
            t = st["turnNo"]
            bt = balls._tracker(mem)
            for raw in st["traps"]:
                p = tuple(raw["position"])
                vec = balls._FACING[raw["facing"]]
                axis = 0 if vec[0] else 1
                fixed, s = (p[1], p[0]) if axis == 0 else (p[0], p[1])
                cands = [tr for tr in bt.tracks if tr.t < t and tr.contains(axis, fixed, s)]
                if cands:
                    tr = max(cands, key=lambda q: q.t)
                    pr = tr.predict(t, mem.walls)
                    if pr is not None:
                        pairs += 1
                        hits += pr[0] == s
                if prev_turn == t - 1:
                    swept += p in prev_hard
            d = balls.danger(st, mem, t)
            prev_hard, prev_turn = d.hard, t
        self.assertGreaterEqual(pairs, 10)
        self.assertGreaterEqual(hits / pairs, 0.9)
        self.assertGreater(swept, 0)


class PlannerIntegrationTests(_FlagsOn):
    def test_whole_sweep_is_banned_for_path(self) -> None:
        # вертикальная рельса x=5 (y=0..12), шар в y=2 катится вниз: метёт y=2..8
        mem = MapMemory()
        cells = [[x, y] for x in range(0, 11) for y in range(0, 13)]
        walls = [[x, -1] for x in range(0, 11)] + [[x, 13] for x in range(0, 11)]
        st = {
            "roundId": "r-sweep", "turnNo": 30, "mapSize": [900, 900],
            "cells": cells, "walls": walls,
            "coins": [[8, 5, 1]],
            "traps": [{"position": [5, 2], "type": "ball", "facing": "down", "active": True}],
            "mice": [_mouse("m1", [2, 5], coins=0)],
        }
        cmd, paths = plan_moves_with_paths(st, mem)
        hard = {(5, y) for y in range(2, 9)}
        for p in paths.get("m1", []):
            self.assertNotIn(tuple(p), hard)

    def test_lost_ball_lane_is_no_stop(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(0, 11) for y in range(0, 21)]
        walls = [[x, -1] for x in range(0, 11)] + [[x, 21] for x in range(0, 11)]
        st1 = {
            "roundId": "r-lost", "turnNo": 10, "mapSize": [900, 900], "cells": cells, "walls": walls,
            "traps": [{"position": [5, 3], "type": "ball", "facing": "up", "active": True}],
            "mice": [_mouse("m1", [1, 18])],
        }
        plan_moves_with_paths(st1, mem)
        # шар потерян (по прогнозу он в видимой клетке, но его там нет); видна только часть рельсы
        vis = [[x, y] for x in range(0, 11) for y in range(10, 21)]
        st2 = dict(st1, turnNo=13, cells=vis, traps=[], mice=[_mouse("m1", [5, 15])])
        d = balls.danger(st2, mem, 13)
        self.assertIn((5, 15), d.no_stop)
        self.assertTrue(d.penalties.get((5, 15), 0) > 0)
        mem2 = MapMemory()
        plan_moves_with_paths(st1, mem2)
        cmd, paths = plan_moves_with_paths(st2, mem2)
        path = paths.get("m1") or []
        if len(path) > 1:
            self.assertNotIn(tuple(path[-1]), d.no_stop)

    def test_hidden_ball_predicted_on_closed_lane(self) -> None:
        mem = MapMemory()
        cells = [[5, y] for y in range(0, 13)]
        walls = [[5, -1], [5, 13]] + [[4, y] for y in range(0, 13)] + [[6, y] for y in range(0, 13)]
        st1 = {"roundId": "r-hid", "turnNo": 1, "cells": cells, "walls": walls,
               "traps": [{"position": [5, 0], "type": "ball", "facing": "down", "active": True}], "mice": []}
        mem.update(st1)
        balls.danger(st1, mem, 1)
        st2 = {"roundId": "r-hid", "turnNo": 4, "cells": [], "walls": [], "traps": [], "mice": []}
        mem.update(st2)
        d = balls.danger(st2, mem, 4)
        # 18 шагов от y=0 вниз по отрезку 0..12: до 12 и назад до y=6 (вверх); метёт 6..0, запас ±1 -> 7..0
        self.assertEqual(d.hard, {(5, y) for y in range(0, 8)})
        self.assertNotIn((5, 10), d.no_stop)


RID = "r-ball"


def _corridor() -> tuple[list[list[int]], list[list[int]]]:
    """Рельса y=100 (x 90..110) и боковой карман (100, 101..104); вокруг стены."""
    cells = [[x, 100] for x in range(90, 111)] + [[100, y] for y in range(101, 105)]
    cs = {tuple(c) for c in cells}
    walls = {(x + dx, y + dy) for x, y in cs for dx in (-1, 0, 1) for dy in (-1, 0, 1)} - cs
    return cells, [list(w) for w in sorted(walls)]


def _arena(turn: int, mice: list, cells: list, walls: list, traps_: list = (), moves: list = ()) -> dict:
    return {"roundId": RID, "turnNo": turn, "size": [900, 900], "cells": cells, "walls": walls,
            "mice": list(mice), "traps": list(traps_), "moves": list(moves)}


class BallEscapeTests(_FlagsOn):
    def _cmd(self, spec: str, mouse: dict, others: list = ()) -> dict:
        cfg.configure("all=1")
        cfg.configure(spec)
        cells, walls = _corridor()
        ball = {"type": "ball", "position": [95, 100], "facing": "right"}
        st = _arena(50, [mouse, *others], cells, walls, [ball])
        payload, _ = plan_moves_with_paths(st, MapMemory())
        return {c["id"]: c for c in payload["mice"]}[mouse["id"]]

    def test_wounded_mouse_leaves_ball_path_instead_of_healing(self) -> None:
        m = _mouse("m", [100, 100])
        m["hp"], m["pocket"]["cheese"] = 50, 1
        self.assertEqual(self._cmd("ball_escape=0", m).get("heal"), 1)
        cmd = self._cmd("ball_escape=1", m)
        self.assertNotIn("heal", cmd)
        self.assertEqual(cmd["path"][0], [100, 101])

    def test_escape_passes_through_waiting_ally(self) -> None:
        cells, walls = _corridor()
        mem = MapMemory()
        mem.cells, mem.walls = {tuple(c) for c in cells}, {tuple(w) for w in walls}
        lane = {(x, 100) for x in range(90, 111)}
        path = balls.escape_path((100, 100), 5, mem, lane, {(100, 101)}, mem.cells)
        self.assertEqual(path, [(100, 101), (100, 102)])
        self.assertEqual(balls.escape_path((100, 100), 1, mem, lane, {(100, 101)}, mem.cells), [])

    def test_escape_prefers_verified_cells(self) -> None:
        mem = MapMemory()
        mem.cells = {(0, 0), (1, 0), (-1, 0), (-1, 1)}
        path = balls.escape_path((0, 0), 5, mem, {(0, 0)}, {(-1, 0)}, {(0, 0), (-1, 0), (-1, 1)})
        self.assertEqual(path, [(-1, 0), (-1, 1)])


class BallHitInferenceTests(_FlagsOn):
    """trapEvents сервер не присылает — удар виден только по HP, кепке и гибели."""

    def _hit(self, hp_after: int | None, hp_before: int = 100, reason: str | None = None,
             visible_lane: bool = False, traps_: list = ()) -> MapMemory:
        cfg.configure("all=1")
        cells, walls = _corridor()
        mem = MapMemory()
        before = _mouse("m", [100, 102])
        before["hp"] = hp_before
        plan_moves_with_paths(_arena(50, [before], cells, walls), mem)
        mem.last_sent_paths["m"] = [(100, 101), (100, 100)]
        mv = {"mouseId": "m", "action": "move", "steps": 2, "position": [100, 100], "alive": hp_after is not None}
        if reason:
            mv["reason"] = reason
        mice = [_mouse("other", [100, 104])]
        if hp_after is not None:
            mice.append({**_mouse("m", [100, 100]), "hp": hp_after})
        now = cells if visible_lane else [c for c in cells if c[0] == 100]
        self.state = _arena(51, mice, now, walls, traps_, [mv])
        self.payload, _ = plan_moves_with_paths(self.state, mem)
        return mem

    def test_hp_drop_marks_rail_hot_then_cools(self) -> None:
        mem = self._hit(25)
        tracks = mem.ball_tracker.tracks
        self.assertEqual([(t.axis, t.fixed, t.guess, t.lost) for t in tracks], [(0, 100, True, True)])
        cmd = next(c for c in self.payload["mice"] if c["id"] == "m")
        self.assertEqual(cmd["path"][0], [100, 101])  # раненая мышь ушла с рельсы
        cells, walls = _corridor()
        vis = [c for c in cells if c[0] == 100]
        later = _arena(52, [_mouse("other", [100, 104])], vis, walls)
        self.assertIn((100, 100), balls.danger(later, mem, 52).hard)
        later["turnNo"] = 51 + balls.HOT_TURNS
        d = balls.danger(later, mem, later["turnNo"])
        self.assertNotIn((100, 100), d.hard)
        self.assertIn((100, 100), d.no_stop)
        later["turnNo"] = 52 + balls.GUESS_TTL
        self.assertEqual(balls.danger(later, mem, later["turnNo"]).no_stop, set())

    def test_hatch_damage_is_not_a_ball_hit(self) -> None:
        self.assertEqual(self._hit(50, reason="trap").ball_tracker.tracks, [])

    def test_visible_empty_rail_is_not_guessed(self) -> None:
        self.assertEqual(self._hit(25, visible_lane=True).ball_tracker.tracks, [])

    def test_visible_ball_needs_no_guess(self) -> None:
        ball = {"type": "ball", "position": [100, 100], "facing": "right"}
        tracks = self._hit(25, traps_=[ball]).ball_tracker.tracks
        self.assertEqual([(t.axis, t.fixed, t.guess, t.lost) for t in tracks], [(0, 100, False, False)])

    def test_ball_kill_marks_rail_not_hatch(self) -> None:
        mem = self._hit(None, hp_before=75, reason="trap")
        self.assertEqual(mem.known_pits, {})
        self.assertIn((0, 100), [(t.axis, t.fixed) for t in mem.ball_tracker.tracks])
        # с hp <= 50 на непройденной клетке причина неизвестна — считаем люком, как раньше
        self.assertIn((100, 100), self._hit(None, hp_before=50, reason="trap").known_pits)


if __name__ == "__main__":
    unittest.main()
