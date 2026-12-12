"""Рельса шара, которую нельзя переждать (цена в поле D, проход, объезд), и ожидание на известном люке."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import balls  # noqa: E402
import config as bot_config  # noqa: E402
import field  # noqa: E402
import fieldnav  # noqa: E402
try:
    import rails  # noqa: E402
except ImportError:  # прогон этих тестов на версии без rails.py
    rails = None
from planner import MapMemory, plan_moves_with_paths  # noqa: E402
from sim_maze import DIRS, view  # noqa: E402

SIZE = 81                      # выход 5x5 вокруг (40, 40)
RAIL = {(25, 40), (25, 41)}    # поперёк коридора y = 40..41


def rect(x0, y0, x1, y1):
    return {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}


CORRIDOR = rect(8, 40, 42, 41) | rect(38, 38, 42, 42)
NEAR = rect(21, 36, 22, 41) | rect(21, 36, 29, 37) | rect(28, 36, 29, 41)    # крюк ~8 клеток
FAR = rect(8, 4, 9, 41) | rect(8, 4, 32, 5) | rect(31, 4, 32, 41)            # крюк ~100 клеток


def mouse(mid, pos, hp=100, coins=0, cheese=0):
    return {"id": mid, "position": list(pos), "facing": "right", "speed": 5, "hp": hp,
            "pocket": {"coins": coins, "cheese": cheese}, "equipment": {}}


class World:
    """Замкнутый прогон: ходы мышей, шары с отскоком, удар 75 HP раз за ход, сыр с конечной клетки."""

    def __init__(self, floor, mice, ball=((25, 40), (0, 1)), cheese=(), explored=True):
        self.floor, self.mice, self.ball, self.cheese = floor, mice, ball, set(cheese)
        self.mem, self.turn, self.moves = MapMemory(), 0, []
        self.walls = {(x + dx, y + dy) for x, y in floor for dx, dy in DIRS.values()} - floor
        self.log = {m["id"]: [tuple(m["position"])] for m in mice}
        self.hits = {m["id"]: 0 for m in mice}
        self.out, self.dead = set(), set()
        self.explored = explored

    def step(self):
        self.turn += 1
        cells, walls = set(), set()
        for m in self.mice:
            c, w = view(self.floor, tuple(m["position"]), m["facing"])
            cells |= c
            walls |= w & self.walls
        seen = set(cells)
        if self.turn == 1 and self.explored:
            cells, walls = self.floor, self.walls
        ball = self.ball
        traps = [{"position": list(ball[0]), "type": "ball", "facing": next(k for k, d in DIRS.items() if d == ball[1])}] \
            if ball and (ball[0] in seen or self.turn == 1) else []
        state = {"roundId": "rail", "turnNo": self.turn, "size": [SIZE, SIZE], "mice": [dict(m) for m in self.mice],
                 "cells": [list(c) for c in cells], "walls": [list(c) for c in walls], "traps": traps, "moves": self.moves,
                 "cheese": [[*c, 1] for c in self.cheese if c in cells]}
        payload, _ = plan_moves_with_paths(state, self.mem)
        cmds = {c["id"]: c for c in payload["mice"]}
        swept = set()
        if ball:
            way, vec = balls.simulate(ball[0], ball[1], balls.SPEED, self.walls)
            self.ball, swept = (way[-1], vec), set(way)
        self.moves = []
        for m in list(self.mice):
            mid, cmd = m["id"], cmds.get(m["id"], {})
            pos, trail = tuple(m["position"]), [tuple(m["position"])]
            if cmd.get("heal"):
                m["hp"] = min(100, m["hp"] + 50 * cmd["heal"])
                m["pocket"]["cheese"] -= cmd["heal"]
            m["facing"] = cmd.get("facing", m["facing"])
            for c in map(tuple, cmd.get("path", ())):
                assert c in self.floor, (mid, cmd)
                m["facing"] = next(k for k, d in DIRS.items() if d == (c[0] - pos[0], c[1] - pos[1]))
                pos = c
                trail.append(c)
            m["position"] = list(pos)
            self.moves.append({"mouseId": mid, "reason": None, "steps": len(trail) - 1, "position": list(pos)})
            if swept & set(trail):
                m["hp"] -= 75
                self.hits[mid] += 1
            self.log[mid].append(pos)
            if pos in self.cheese and m["pocket"]["cheese"] < 2:
                self.cheese.discard(pos)
                m["pocket"]["cheese"] += 1
            if m["hp"] <= 0:
                self.dead.add(mid)
                self.mice.remove(m)
            elif max(abs(pos[0] - 40), abs(pos[1] - 40)) <= 2:
                self.out.add(mid)
                self.mice.remove(m)

    def run(self, turns):
        while self.mice and self.turn < turns:
            self.step()
        return self


class FlagCase(unittest.TestCase):
    def setUp(self):
        self._saved = bot_config.flags_dict()
        bot_config.configure("all=1")

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(bot_config.FLAGS, k, v)


class RailTests(FlagCase):
    def assertOut(self, w, *ids):
        self.assertEqual((w.out, w.dead), (set(ids), set()), w.log)
        for mid, way in w.log.items():
            self.assertFalse(RAIL & set(way), (mid, way))  # ни один ход не кончился на рельсе

    def test_healthy_mouse_goes_through_and_ends_turn_behind_the_rail(self):
        for coins in (0, 4):
            w = World(CORRIDOR, [mouse("a", (18, 40), coins=coins)]).run(25)
            self.assertOut(w, "a")
            self.assertEqual(w.hits["a"], 1, w.log)

    def test_rail_discovered_on_the_way(self):
        w = World(CORRIDOR, [mouse("a", (12, 40))], explored=False).run(30)
        self.assertOut(w, "a")
        self.assertLessEqual(w.hits["a"], 1, w.log)

    def test_wounded_without_cheese_takes_the_long_way_round(self):
        w = World(CORRIDOR | FAR, [mouse("a", (24, 40), hp=75, coins=3)]).run(60)
        self.assertOut(w, "a")
        self.assertEqual(w.hits["a"], 0)

    def test_healthy_mouse_prefers_rail_to_the_long_way(self):
        w = World(CORRIDOR | FAR, [mouse("a", (24, 40))]).run(60)
        self.assertOut(w, "a")
        self.assertEqual(w.hits["a"], 1)

    def test_wounded_in_closed_pocket_fetches_cheese_first(self):
        w = World(CORRIDOR | rect(8, 10, 9, 41), [mouse("a", (24, 40), hp=75, coins=1)], cheese=[(8, 12)]).run(60)
        self.assertOut(w, "a")
        self.assertEqual(w.hits["a"], 1)

    def test_wounded_never_crosses_even_with_coins(self):
        w = World(CORRIDOR, [mouse("a", (24, 40), hp=75, coins=5)]).run(40)
        self.assertEqual((w.dead, w.hits["a"]), (set(), 0), w.log)
        self.assertLess(max(x for x, _ in w.log["a"]), 25)

    def test_wounded_with_cheese_heals_then_crosses(self):
        for hp in (60, 75):  # 60 лечит и обычная политика, 75 — только проход через рельсу
            w = World(CORRIDOR, [mouse("a", (24, 40), hp=hp, cheese=1)]).run(25)
            self.assertOut(w, "a")
            self.assertEqual(w.hits["a"], 1, w.log)

    def test_near_detour_is_taken_without_a_hit(self):
        w = World(CORRIDOR | NEAR, [mouse("a", (24, 41), coins=3)]).run(25)
        self.assertOut(w, "a")
        self.assertEqual(w.hits["a"], 0, w.log)

    def test_price_is_removed_with_the_ball(self):
        w = World(CORRIDOR | NEAR, [mouse("a", (18, 40))])
        w.step()
        fld = field.get(w.mem)
        self.assertGreaterEqual(fld.cost((25, 40)), field.BALL_TOLL)
        w.ball = None
        w.mice[0].update(position=[24, 40], facing="right")  # обе клетки рельсы на виду, шара нет
        w.step()
        self.assertLess(fld.cost((25, 40)), field.BALL_TOLL)
        self.assertLess(fld.cost((25, 41)), field.BALL_TOLL)

    def test_mice_behind_are_not_jammed(self):
        w = World(CORRIDOR, [mouse("a", (24, 40), coins=5), mouse("b", (23, 40), coins=5), mouse("c", (22, 40), coins=4)]).run(40)
        self.assertOut(w, "a", "b", "c")
        # первой нельзя (и идти ей некуда) — задняя всё равно проходит
        w = World(CORRIDOR, [mouse("a", (24, 40), hp=75, coins=5), mouse("b", (23, 40), coins=5)]).run(40)
        self.assertEqual((w.out, w.dead), ({"b"}, set()), w.log)

    def test_mouse_on_the_rail_leaves_before_healing(self):
        w = World(CORRIDOR, [mouse("a", (25, 41), hp=50, cheese=1)])
        state_pos = w.log["a"]
        w.step()
        self.assertNotIn(state_pos[-1], RAIL)


class AnyRailTests(FlagCase):
    """Рельсы, где ждать можно: срок ожидания общий для любой длины."""

    ROOM = rect(8, 40, 19, 41) | rect(20, 40, 25, 45) | rect(26, 44, 42, 45) | rect(39, 38, 42, 45) | rect(38, 38, 42, 42)

    def assertNoPacing(self, w, mid, window=24):
        way = w.log[mid]
        for i in range(len(way) - window):
            self.assertGreater(len(set(way[i:i + window])), 3, (i, way))

    def test_window_is_used_without_a_hit(self):
        # рельса длиной 6 поперёк дороги в комнате, HP 50 без сыра: удар смертелен, пройти можно только в окно
        for s in range(6):
            for d in (1, -1):
                w = World(self.ROOM, [mouse("a", (14, 40), hp=50, coins=1)], ball=((22, 40 + s), (0, d)))
                w.run(70)
                self.assertEqual((w.out, w.hits["a"]), ({"a"}, 0), (s, d, w.log))

    def test_rail_along_the_corridor_no_pacing(self):
        # случай 47b4e348: рельса идёт вдоль одного из двух рядов коридора
        floor = rect(8, 40, 21, 41) | rect(20, 30, 21, 41) | rect(20, 30, 42, 31) | rect(41, 30, 42, 42) | rect(38, 38, 42, 42)
        for hp, cheese in ((50, 0), (40, 0), (100, 0)):
            for s in range(12):
                w = World(floor, [mouse("a", (15, 41), hp=hp, coins=2, cheese=cheese)], ball=((21, 30 + s), (0, 1)))
                w.run(80)
                self.assertEqual((w.out, w.dead), ({"a"}, set()), (hp, s, w.log))
                self.assertNoPacing(w, "a")

    def test_unseen_ball_healthy_mouse_pays_one_hit_at_most(self):
        # случай 6090ed2d: шар где-то на рельсе, но позиция потеряна; окна не увидеть
        w = World(self.ROOM, [mouse("a", (17, 40), coins=1)], ball=((22, 43), (0, 1)))
        w.step()
        for tr in w.mem.ball_tracker.tracks:
            tr.lost = True
        w.run(70)
        self.assertEqual((w.out, w.dead), ({"a"}, set()), w.log)
        self.assertLessEqual(w.hits["a"], 1)

    def test_stall_counter_survives_pacing_but_not_a_detour(self):
        mem = MapMemory()
        for t in range(20):
            rails.on_update(mem, {"pace": (10 + t % 2, 5), "walk": (10 + t, 5)}, [], t)
        self.assertTrue(rails._stalled(mem.rail_state.trail["pace"]))
        self.assertFalse(rails._stalled(mem.rail_state.trail["walk"]))

    def test_turns_are_not_searched_when_no_goal_is_reachable(self):
        # Три полных перебора по 12 ходов впустую занимали до 0,4 с (симулятор, seed 909, ход 853)
        w = World(CORRIDOR, [mouse("a", (12, 40), hp=50, coins=1)])
        w.step()
        fld, search = field.get(w.mem), rails._search
        rails._search = lambda *a: self.fail("перебор без достижимой цели")
        try:
            got = rails._plan(fld, (12, 40), 5, w.mem.rail_state.rails, {(25, 40)}, 0, set(), set(), set(), True)
        finally:
            rails._search = search
        self.assertIsNone(got)

    def test_started_crossing_is_kept_far_from_the_rail_until_the_deadline(self):
        # r20261212-150438, lab_2-3 2797bb59: план отвёл мышь от рельсы ждать окна, режим сняли, и всё повторялось 617 ходов
        w = World(CORRIDOR, [mouse("a", (12, 40), hp=50, coins=1)])
        w.step()
        mem, turn = w.mem, 2
        m = mouse("a", (12, 40), hp=50, coins=1)  # 13 клеток до рельсы — дальше NEAR
        st = mem.rail_state
        start = field.get(mem).at((20, 40))
        st.active["a"] = (start, turn + 5, False, (25, 40))
        rails.crossing(m, mem, turn, set(), set())
        self.assertTrue("a" in st.active or "a" in st.closed)
        st.active["a"] = (start, turn - 1, False, (25, 40))  # срок вышел: рельсу закрываем, а не начинаем заново
        self.assertIsNone(rails.crossing(m, mem, turn, set(), set()))
        self.assertIn("a", st.closed)


class HotCellTests(unittest.TestCase):
    def test_hot_cells_match_simulation(self):
        for length in range(2, 18):
            walls = {(-1, 0), (length, 0)}
            for s in range(length):
                for d in (1, -1):
                    pos, vec, hot = (s, 0), (d, 0), set(range(length))
                    for _ in range(40):
                        way, vec = balls.simulate(pos, vec, balls.SPEED, walls)
                        pos = way[-1]
                        hot &= {c[0] for c in way}
                    self.assertEqual(balls.hot_indices(length, balls._unfold(s, d, length)), hot, (length, s, d))
        self.assertEqual(balls.hot_indices(4, None), {0, 1, 2, 3})

    def test_long_rail_has_no_toll(self):
        mem = MapMemory()
        cells = [[5, y] for y in range(0, 12)]
        st = {"roundId": "r", "turnNo": 1, "cells": cells, "walls": [[5, -1], [5, 12]], "mice": [],
              "traps": [{"position": [5, 3], "type": "ball", "facing": "down"}]}
        mem.update(st)
        d = balls.danger(st, mem, 1)
        self.assertEqual(d.toll, set())
        self.assertTrue(d.hard)


class HatchTests(FlagCase):
    def _turn(self, cheese=0, hp=100, turn=30, fired=29):
        floor = rect(16, 10, 17, 15) | rect(8, 15, 25, 16)  # развилка: север / запад / восток
        mem = MapMemory()
        trap = (18, 16)
        mice = [mouse("a", (10, 15)), mouse("b", (24, 15)), mouse("c", trap, hp=hp, coins=4, cheese=cheese)]
        ring = {(x + dx, y + dy) for x, y in floor for dx, dy in DIRS.values()} - floor
        ring -= {(16, 9), (17, 9), (7, 15), (7, 16), (26, 15), (26, 16)}
        state = {"roundId": "hatch", "turnNo": turn, "size": [SIZE, SIZE], "mice": mice, "moves": [],
                 "cells": [list(c) for c in floor], "walls": [list(c) for c in ring]}
        mem.round_id = "hatch"
        mem.verified_safe |= floor - {trap}
        mem.known_pits[trap] = mem.known_traps[trap] = fired + 1
        orig, calls = fieldnav.follower_path, []
        fieldnav.follower_path = lambda plan, m, *a, **k: calls.append(m["id"]) or []  # «стой на месте»
        try:
            payload, _ = plan_moves_with_paths(state, mem)
        finally:
            fieldnav.follower_path = orig
        return trap, calls, next(c for c in payload["mice"] if c["id"] == "c")

    def test_waiting_mouse_leaves_a_known_hatch(self):
        trap, held, cmd = self._turn()
        self.assertIn("c", held)
        self.assertIn("path", cmd)
        self.assertNotEqual(tuple(cmd["path"][-1]), trap)
        self.assertEqual(len(cmd["path"]), 1)

    def test_heals_on_a_cold_hatch_but_leaves_a_rearming_one(self):
        self.assertIn("heal", self._turn(cheese=1, hp=50)[2])
        self.assertIn("path", self._turn(cheese=1, hp=50, fired=26)[2])  # в начале следующего хода ударит снова


if __name__ == "__main__":
    unittest.main()
