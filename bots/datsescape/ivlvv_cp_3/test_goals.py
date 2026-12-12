from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as cfg  # noqa: E402
import goals  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402

SIZE = [911, 911]
C = 455


def _mouse(mid: str, pos, coins: int = 0, cheese: int = 0, hp: int = 100, speed: int = 5) -> dict:
    return {
        "id": mid,
        "position": list(pos),
        "facing": "up",
        "speed": speed,
        "hp": hp,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": {"boots": 0, "belt": 0, "armor": 0, "cap": 0},
    }


def _mem(cells=(), walls=(), turn: int = 10, size=SIZE, rid: str = "r-e") -> MapMemory:
    mem = MapMemory()
    st = {"roundId": rid, "turnNo": turn, "cells": [list(c) for c in cells], "walls": [list(w) for w in walls], "mice": []}
    if size is not None:
        st["size"] = size
    mem.update(st)
    goals.on_update(st, mem)
    return mem


class FlagCase(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = cfg.flags_dict()
        cfg.configure("evac_goals=1")

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(cfg.FLAGS, k, v)


class CentreTests(FlagCase):
    def test_centre_from_size_and_kept_when_size_missing(self) -> None:
        mem = _mem(cells=[(100, 400)])
        self.assertEqual(mem.exit_pos, (C, C))
        self.assertIn((C + 2, C - 2), mem.exit_cells)
        st = {"roundId": "r-e", "turnNo": 11, "cells": [[101, 400]], "mice": []}
        mem.update(st)
        self.assertEqual(mem.exit_pos, (C, C))  # без кэша была бы догадка (450, 450)

    def test_map_radius(self) -> None:
        self.assertAlmostEqual(goals.map_radius(_mem()), 449, delta=1.5)


class EvacTests(FlagCase):
    def test_full_pocket(self) -> None:
        self.assertTrue(goals.must_evacuate(_mouse("m", (40, C), coins=5), _mem(), 10))

    def test_far_with_few_coins_keeps_looting(self) -> None:
        self.assertFalse(goals.must_evacuate(_mouse("m", (40, C), coins=3), _mem(), 10))

    def test_inner_zone_always_evacuates(self) -> None:
        self.assertTrue(goals.must_evacuate(_mouse("m", (C + 150, C), coins=0), _mem(), 10))
        self.assertFalse(goals.must_evacuate(_mouse("m", (C + 300, C), coins=0), _mem(), 10))

    def test_short_known_path_with_three_coins(self) -> None:
        # Прямой известный коридор от выхода: поле расстояний даёт ~ (x-457) клеток
        cells = [(x, C) for x in range(C, C + 260)]
        mem = _mem(cells=cells)
        self.assertEqual(goals.est_cells_to_exit((C + 240, C), mem), 238)
        # 238 клеток / 5 = 48 ходов > 30 -> нет; на 120 клетках = 24 хода, но это уже внутреннее кольцо
        self.assertFalse(goals.must_evacuate(_mouse("m", (C + 240, C), coins=3), mem, 10))
        self.assertTrue(goals.must_evacuate(_mouse("m", (C + 240, C), coins=3, speed=8), mem, 10))  # 30 ходов

    def test_turns_left_trigger(self) -> None:
        mem = _mem()
        pos = (C + 300, C)  # ~ (298*1.6)/5 = 96 ходов
        self.assertFalse(goals.must_evacuate(_mouse("m", pos, coins=1), mem, 600))
        self.assertTrue(goals.must_evacuate(_mouse("m", pos, coins=1), mem, 780))
        self.assertFalse(goals.must_evacuate(_mouse("m", pos, coins=0), mem, 780))


class EvacCheeseTests(FlagCase):
    """test-25 703a03: 7 монет, hp 100, сыр в 3-5 шагах не взят, смерть без сыра."""

    def setUp(self) -> None:
        super().setUp()
        cfg.configure("evac_cheese=1")
        # Коридор вдоль y=C и ответвление вверх длиной 12 в x=700
        self.cells = [(x, C) for x in range(600, 760)] + [(700, C - d) for d in range(1, 13)]
        self.pos = (700, C)

    def _goal(self, at, turn=100, avoid=(), **kw):
        mem = _mem(cells=self.cells)
        mem.cheese[at] = 1
        return goals.evac_cheese_goal(_mouse("m", self.pos, coins=5, **kw), mem, turn, avoid)

    def test_radius_depends_on_stock(self) -> None:
        self.assertEqual(self._goal((700, C - 8)), (700, C - 8))
        self.assertIsNone(self._goal((700, C - 9)))
        self.assertEqual(self._goal((700, C - 4), cheese=1), (700, C - 4))
        self.assertIsNone(self._goal((700, C - 5), cheese=1))
        self.assertIsNone(self._goal((700, C - 1), cheese=2))  # карман сыра полон

    def test_walking_distance_not_manhattan(self) -> None:
        self.assertIsNone(self._goal((702, C - 2)))  # за стеной/в тумане: по известным клеткам пути нет

    def test_avoid_and_time(self) -> None:
        self.assertIsNone(self._goal((700, C - 3), avoid={(700, C - 2)}))
        self.assertIsNone(self._goal((700, C - 3), turn=830))  # ходов впритык — к выходу

    def test_claimed_cheese_is_skipped_but_passable(self) -> None:
        mem = _mem(cells=self.cells)
        mem.cheese.update({(700, C - 3): 1, (700, C - 6): 1})
        m = _mouse("m", self.pos, coins=5)
        self.assertEqual(goals.evac_cheese_goal(m, mem, 100, (), {(700, C - 3)}), (700, C - 6))

    def test_near_exit_no_detour(self) -> None:
        mem = _mem(cells=[(x, C) for x in range(C, C + 60)])
        mem.cheese[(C + 43, C)] = 1
        self.assertIsNone(goals.evac_cheese_goal(_mouse("m", (C + 40, C), coins=5), mem, 100))

    def test_planner_hook_and_flag(self) -> None:
        state = {
            "roundId": "r-ec", "turnNo": 100, "size": SIZE, "cells": [list(c) for c in self.cells],
            "walls": [], "cheese": [[700, C - 4, 1]], "mice": [_mouse("m", self.pos, coins=5)],
        }
        cfg.configure("evac_cheese=1")
        on = plan_moves_with_paths(state, MapMemory())[0]["mice"][0]["path"]
        self.assertEqual(on[-1], [700, C - 4])
        cfg.configure("evac_cheese=0")
        off = plan_moves_with_paths(state, MapMemory())[0]["mice"][0]["path"]
        self.assertNotEqual(off[-1], [700, C - 4])

    def test_planner_hook_without_field(self) -> None:
        cfg.configure("field=0")
        self.test_planner_hook_and_flag()

    def test_wounded_mouse_keeps_its_route(self) -> None:
        state = {
            "roundId": "r-ecw", "turnNo": 100, "size": SIZE, "cells": [list(c) for c in self.cells],
            "walls": [], "cheese": [[700, C - 7, 1]], "mice": [_mouse("m", self.pos, coins=5, hp=50)],
        }
        paths = []
        for spec in ("evac_cheese=1", "evac_cheese=0"):
            cfg.configure(spec)
            paths.append(plan_moves_with_paths(state, MapMemory())[0])
        self.assertEqual(paths[0], paths[1])


class DetourTests(FlagCase):
    def test_detour_radius_in_turns(self) -> None:
        mem = _mem()
        far = (C + 380, C)
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=5), mem, 10, True), 0)
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=0), mem, 10, False), 10)  # 4 хода
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=2), mem, 10, False), 7)   # 3 хода
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=2), mem, 10, True), 2)    # 1 ход
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=2), mem, 850, False), 0)  # нет времени

    def test_boots_extend_detour(self) -> None:
        mem = _mem()
        far = (C + 380, C)
        mem.equipment[(far[0], far[1] + 9)] = ("boots", {})
        self.assertEqual(goals.max_loot_detour(_mouse("m", far, coins=2), mem, 10, False), 10)


class RingTests(FlagCase):
    def test_detects_synthetic_mid_ring_as_highway(self) -> None:
        cells, walls = set(), set()
        for deg in range(0, 360):
            a = math.radians(deg)
            for r in (219, 220, 221, 222):
                cells.add((int(round(C + r * math.cos(a))), int(round(C + r * math.sin(a)))))
            for r in (217, 225):
                walls.add((int(round(C + r * math.cos(a))), int(round(C + r * math.sin(a)))))
        # радиальный коридор шириной 3 со стенами — не кольцо
        radial = {(C + dx, C - r) for r in range(150, 200) for dx in (0, 1, 2)}
        radial_walls = {(C + dx, C - r) for r in range(150, 200) for dx in (-1, 3)}
        walls -= cells
        mem = _mem(cells=cells | radial, walls=walls | radial_walls)
        st = mem.e_goals
        self.assertTrue({220, 221} <= st.ring_radii)
        self.assertFalse(any(r < 210 for r in st.ring_radii))
        self.assertIn((C + 220, C), mem.highway_cells)
        self.assertNotIn((C, C - 170), mem.highway_cells)


class RecallTests(FlagCase):
    def test_recall_battered_far_squad(self) -> None:
        mem = _mem()
        mice = [_mouse("a", (C + 400, C), hp=40), _mouse("b", (C + 401, C), hp=30, coins=1)]
        self.assertTrue(goals.squad_recall(mice, mem, 200))

    def test_no_recall_cases(self) -> None:
        mem = _mem()
        far = (C + 400, C)
        self.assertFalse(goals.squad_recall([_mouse(str(i), far, hp=30) for i in range(3)], mem, 200))  # сервер: нужно < 3
        self.assertFalse(goals.squad_recall([_mouse("a", far, hp=30), _mouse("b", far, hp=80)], mem, 200))
        self.assertFalse(goals.squad_recall([_mouse("a", far, hp=30, cheese=1)], mem, 200))
        self.assertFalse(goals.squad_recall([_mouse("a", far, hp=30, coins=2)], mem, 200))
        self.assertFalse(goals.squad_recall([_mouse("a", (C + 100, C), hp=30)], mem, 200))
        self.assertFalse(goals.squad_recall([_mouse("a", far, hp=30)], mem, 800))  # свежий отряд не успеет

    def test_coin_carrier_close_to_known_exit_not_recalled(self) -> None:
        cells = [(x, C) for x in range(C, C + 260)]
        mem = _mem(cells=cells)
        self.assertFalse(goals.squad_recall([_mouse("a", (C + 240, C), hp=30, coins=1, speed=7)], mem, 200))


class PlannerIntegrationTests(FlagCase):
    def test_inner_zone_mouse_ignores_side_coin_and_goes_to_exit(self) -> None:
        cells = [(x, C) for x in range(C, C + 160)] + [(C + 150, C - dy) for dy in range(1, 7)]
        st = {
            "roundId": "r-int",
            "turnNo": 100,
            "size": SIZE,
            "cells": [list(c) for c in cells],
            "coins": [[C + 150, C - 6, 1]],
            "mice": [_mouse("m", (C + 150, C))],
        }
        cmd, _ = plan_moves_with_paths(st, MapMemory())
        path = cmd["mice"][0]["path"]
        self.assertEqual(path[-1], [C + 145, C])

    def test_recall_whole_squad_in_planner(self) -> None:
        st = {
            "roundId": "r-rec",
            "turnNo": 200,
            "size": SIZE,
            "cells": [[C + 400, C], [C + 401, C]],
            "mice": [_mouse("a", (C + 400, C), hp=40), _mouse("b", (C + 401, C), hp=20)],
        }
        cmd, _ = plan_moves_with_paths(st, MapMemory())
        self.assertTrue(cmd.get("recall"))  # верхний уровень команды, см. OpenAPI command.Player
        self.assertEqual(sorted(c["id"] for c in cmd["mice"]), ["a", "b"])

    def test_flag_off_keeps_legacy(self) -> None:
        cfg.configure("evac_goals=0")
        st = {
            "roundId": "r-rec",
            "turnNo": 200,
            "size": SIZE,
            "cells": [[C + 400, C], [C + 401, C]],
            "mice": [_mouse("a", (C + 400, C), hp=40), _mouse("b", (C + 401, C), hp=20)],
        }
        cmd, _ = plan_moves_with_paths(st, MapMemory())
        self.assertFalse(any(c.get("recall") for c in cmd["mice"]))


class DeadEndTests(FlagCase):
    """Тупики: живые test-18 (6b6a 819-835) и test-19 (620-820: 2 мыши с 11 монетами в комнате у выхода)."""

    def _room(self):
        room = {(x, y) for x in range(100, 106) for y in range(100, 106)}
        corridor = {(x, 102) for x in range(90, 100)}
        walls = {(x, y) for x in range(99, 107) for y in (99, 106)} | {(x, y) for x in (99, 106) for y in range(99, 107)}
        walls -= {(99, 102)}
        walls |= {(x, y) for x in range(90, 99) for y in (101, 103)}
        return _mem(cells=room | corridor, walls=walls)

    def test_lingering_in_closed_room_marks_box_not_outside(self) -> None:
        mem = self._room()
        loop = [(105, 105), (104, 105), (103, 104), (102, 103), (101, 102), (102, 101), (103, 101), (104, 102)]
        res = [goals.deadend_update("m", loop[i % len(loop)], mem, 10 + i) for i in range(goals.DEADEND_WINDOW)]
        self.assertEqual(res, [False] * (goals.DEADEND_WINDOW - 1) + [True])
        t = 10 + goals.DEADEND_WINDOW
        self.assertTrue(goals.is_dead(mem, (103, 103), t))
        self.assertFalse(goals.is_dead(mem, (91, 102), t))  # вне рамки (+MARGIN) — не трогаем
        self.assertNotIn((89, 102), goals.dead_targets(mem, t))  # фронтир за коридором — живой
        self.assertFalse(goals.is_dead(mem, (103, 103), t + goals.DEADEND_TTL))
        pens = {}
        goals.deadend_penalties(pens, mem, t)
        self.assertEqual(pens.get((103, 103)), goals.DEADEND_PEN)

    def test_no_mark_when_standing_held_or_progressing(self) -> None:
        mem = self._room()
        stand = [goals.deadend_update("a", (103, 103), mem, 10 + i) for i in range(20)]
        self.assertFalse(any(stand))
        loop = [(105, 105), (104, 105), (104, 104), (105, 104)]
        held = [goals.deadend_update("b", loop[i % 4], mem, 10 + i, moving_ok=False) for i in range(20)]
        self.assertFalse(any(held))
        cells = [(x, 100) for x in range(100, 200)]
        mem2 = _mem(cells=cells)
        prog = [goals.deadend_update("c", (100 + 2 * i, 100), mem2, 10 + i) for i in range(20)]
        self.assertFalse(any(prog))

    def test_scout_leaves_closed_corner_for_real_frontier(self) -> None:
        # Комната закрыта стенами со стороны выхода (юго-восток); единственный туман — карман на западе.
        # Раньше A* «прогрессировал» в ближний к выходу угол (10,4) и мышь крутилась там.
        cells = {(x, y) for x in range(0, 11) for y in range(0, 5)}
        walls = {(11, y) for y in range(-1, 6)} | {(x, -1) for x in range(-1, 12)} | {(x, 5) for x in range(-1, 12)}
        walls |= {(-1, y) for y in range(0, 5) if y != 2} | {(-2, 2)}
        st = {"roundId": "r-corner", "turnNo": 50, "size": SIZE, "cells": [list(c) for c in cells],
              "walls": [list(w) for w in walls], "mice": [_mouse("m", (5, 2))]}
        cfg.configure("all=1")
        _, paths = plan_moves_with_paths(st, MapMemory())
        self.assertLess(paths["m"][-1][0], 5, paths["m"])  # к туману на западе, а не в угол (10,4)
        cfg.configure("all=1,evac_goals=0")
        _, paths = plan_moves_with_paths(st, MapMemory())
        self.assertGreater(paths["m"][-1][0], 5, paths["m"])  # legacy: в угол


if __name__ == "__main__":
    unittest.main()
