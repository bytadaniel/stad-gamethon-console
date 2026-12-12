"""Удар шара и скрытый люк в один ход: 75 + 50 убивают здоровую мышь.

Три смерти lab_5 с HP 100 и грузом (r20261212-201854, r20261212-203844). Шар бьёт мышь один раз за ход, вторым
был люк: он остановил мышь на пути, который начинался под шаром. Карты — по кадрам тех ходов.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import balls  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402


def scene(rows, x0, y0):
    cells, walls = [], []
    for y, row in enumerate(rows, y0):
        for x, ch in enumerate(row, x0):
            if ch != "?":
                (walls if ch == "#" else cells).append([x, y])
    return cells, walls


def first_turns(rows, x0, y0, pos, ball, facing, turns, eq=None, cheese=2):
    """Середина раунда (не спавн): сперва видна вся сцена с шаром, дальше мышь стоит и шара не видит. Путь на последнем ходу."""
    cells, walls = scene(rows, x0, y0)
    mem, paths = MapMemory(), {}
    for t in range(1, turns + 1):
        state = {"roundId": "bounce", "turnNo": 264 + t, "size": [900, 900],
                 "cells": cells if t == 1 else [list(pos)], "walls": walls,
                 "moves": [{"mouseId": "a", "action": "turn", "requested": 0, "steps": 0, "completed": True,
                            "alive": True, "position": list(pos), "facing": "up"}],
                 "traps": [{"position": list(ball), "type": "ball", "facing": facing}] if t == 1 else [],
                 "mice": [{"id": "a", "position": list(pos), "facing": "up", "speed": 7, "hp": 100,
                           "pocket": {"coins": 6, "cheese": cheese}, "equipment": eq or {}}]}
        _, paths = plan_moves_with_paths(state, mem)
    return [tuple(c) for c in paths.get("a", ())], mem


# e31c2da4, ход 271: рельса y = 550, за ней непройденный коридор x = 610; люк был на (610, 544)
E31C = ["#?????????????", *["#.############"] * 13, "#..........???", "#.############", "#############?"]


class Trim(unittest.TestCase):
    PATH = [(610, y) for y in range(550, 543, -1)]
    RAIL = {(x, 550) for x in range(610, 620)}

    def cut(self, safe=(), stops=(), rail=None, pos=(610, 551)):
        return balls.stop_behind(self.PATH, pos, self.RAIL if rail is None else rail, set(stops), set(safe))

    def test_stops_right_behind_the_rail(self):
        self.assertEqual(self.cut(), self.PATH[:2])

    def test_verified_cells_are_free(self):
        self.assertEqual(self.cut(safe=self.PATH), self.PATH)
        self.assertEqual(self.cut(safe=self.PATH[:4]), self.PATH[:4])

    def test_no_ball_on_the_way(self):
        self.assertEqual(self.cut(rail=set()), self.PATH)

    def test_starts_under_the_ball(self):  # 3ec6e8be, ход 249: стояла на рельсе
        self.assertEqual(self.cut(rail={(610, 551)}), self.PATH[:1])

    def test_never_stops_where_forbidden(self):
        self.assertEqual(self.cut(stops=[(610, 549)]), self.PATH[:3])
        self.assertEqual(self.cut(stops=self.PATH), self.PATH)


class Scenes(unittest.TestCase):
    def test_open_rail_may_bounce_from_the_fog(self):
        # 7de9d58e, ход 577: шар (450, 532) шёл вверх, нижний конец рельсы в тумане. Он вернулся и ударил на (450, 531)
        rows = ["#############", "....##......#", "....##......#", "##..##..##..#", "##..##..#??.#", "##......#????", "##......#????"]
        cells, walls = scene(rows, 440, 529)
        mem = MapMemory()
        mem.cells, mem.walls = {tuple(c) for c in cells}, {tuple(c) for c in walls}
        ball = {"position": [450, 532], "type": "ball", "facing": "up"}
        balls.danger({"cells": cells, "walls": walls, "traps": [ball]}, mem, 576)
        out = balls.danger({"cells": [[447, 531]], "mice": []}, mem, 577)
        self.assertNotIn((450, 531), out.hard)
        self.assertIn((450, 531), out.maybe)

    def test_healthy_mouse_crosses_but_does_not_run_on(self):
        path, _ = first_turns(E31C, 609, 536, (610, 551), (613, 550), "left", 5)
        self.assertTrue(path and path[1] == (610, 550), path)         # рельса не закрыта
        self.assertEqual(path[-1], (610, 549), path)

    def test_cap_runs_on(self):
        path, _ = first_turns(E31C, 609, 536, (610, 551), (613, 550), "left", 5, eq={"cap": 1})
        self.assertGreater(len(path), 4, path)


if __name__ == "__main__":
    unittest.main()
