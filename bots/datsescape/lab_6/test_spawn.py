"""Спавн снаружи — стена: границы по позициям отряда и ответам "spawn", выход изнутри, повторное появление."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as bot_config  # noqa: E402
from planner import MapMemory, _spawn_area, plan_moves_with_paths  # noqa: E402
from test_rails import DIRS, SIZE, mouse, rect  # noqa: E402

SPAWN = rect(20, 38, 24, 42)
# Прямая дорога к выходу (40, 40) идёт сквозь спавн, в обход — коридором снизу
FLOOR = SPAWN | rect(10, 39, 19, 40) | rect(25, 39, 42, 40) | rect(14, 41, 15, 47) | rect(14, 46, 31, 47) | rect(30, 41, 31, 47)
WALLS = {(x + dx, y + dy) for x, y in FLOOR for dx, dy in DIRS.values()} - FLOOR
INSIDE = ((20, 38), (22, 39), (24, 40), (21, 42), (23, 41))


class World:
    """Правила входа: simulation.rs phase_paths — клетка спавна доступна только из того же спавна."""

    def __init__(self, at, spawn=SPAWN):
        self.at, self.spawn, self.mem, self.turn, self.moves = dict(at), spawn, MapMemory(), 0, []
        self.left = {i: 0 for i, p in self.at.items() if p not in spawn}
        self.refused = 0

    def state(self):
        mice = [{**mouse(i, p), "immunityTurns": max(0, self.left.get(i, -9) + 5 - self.turn)} for i, p in self.at.items()]
        return {"roundId": "spawn", "turnNo": self.turn, "size": [SIZE, SIZE], "mice": mice,
                "cells": [list(c) for c in FLOOR], "walls": [list(c) for c in WALLS], "moves": self.moves}

    def step(self):
        self.turn += 1
        cmds = {c["id"]: c for c in plan_moves_with_paths(self.state(), self.mem)[0].get("mice", ())}
        self.moves = []
        for i in list(self.at):
            steps, why = 0, None
            for p in map(tuple, cmds.get(i, {}).get("path", ())):
                if p in self.spawn and self.at[i] not in self.spawn:
                    why = "spawn"
                    self.refused += 1
                    break
                self.at[i], steps = p, steps + 1
            if i not in self.left and self.at[i] not in self.spawn:
                self.left[i] = self.turn
            self.moves.append({"mouseId": i, "steps": steps, "reason": why, "position": list(self.at[i])})
            if max(abs(self.at[i][0] - 40), abs(self.at[i][1] - 40)) <= 2:
                del self.at[i]


class SpawnTests(unittest.TestCase):
    def setUp(self):
        bot_config.configure("")

    def test_one_answer_closes_a_foreign_spawn(self):
        # r20261212-205858, lab_5-3: клетка за ответ, и три мыши 351 ход лезли в (886, 536)
        w = World({"a": (12, 40)})
        for _ in range(30):
            w.step()
            if not w.at:
                break
        self.assertEqual((w.at, w.refused), ({}, 1))
        self.assertEqual(w.mem.spawn_shut, SPAWN)

    def test_squad_leaves_and_never_turns_back(self):
        w = World(dict(zip("abcde", INSIDE)))
        for _ in range(12):
            w.step()
        self.assertEqual((w.at, w.refused), ({}, 0))

    def test_open_while_anyone_is_inside(self):
        mem = MapMemory()
        w = World(dict(zip("ab", INSIDE)))
        w.turn = 1
        mem.update(w.state())
        w.turn, w.at["a"], w.left["a"] = 2, (25, 40), 2
        mem.update(w.state())
        self.assertFalse(mem.walls & SPAWN)
        w.turn, w.at["b"], w.left["b"] = 3, (25, 39), 3
        mem.update(w.state())
        self.assertGreaterEqual(len(mem.walls & SPAWN), 6)
        self.assertTrue(mem.walls & SPAWN <= mem.spawn_shut)
        self.assertFalse(mem.cells & mem.spawn_shut)

    def test_squad_born_in_a_closed_spawn_gets_out(self):
        w = World({"a": (12, 40)})
        while w.at:
            w.step()
        self.assertTrue(SPAWN <= w.mem.walls)
        w.step()  # ход без мышей
        w.at, w.left = dict(zip("vwxyz", INSIDE)), {}
        for _ in range(14):
            w.step()
        self.assertEqual((w.at, w.refused), ({}, 1))

    def test_bot_started_in_the_middle_of_a_round_closes_nothing(self):
        mem = MapMemory()
        w = World({"a": (30, 40), "b": (31, 40)})
        w.turn = 200
        for _ in range(2):
            mem.update(w.state())
            w.turn += 1
        self.assertEqual(mem.spawn_shut, set())

    def test_area_takes_only_what_is_certain(self):
        self.assertEqual(_spawn_area({(5, 5)}, set()), {(5, 5)})
        self.assertEqual(_spawn_area({(5, 5)}, {(4, 5)}), {(5, 5), (6, 5), (7, 5), (8, 5), (9, 5)})
        self.assertEqual(len(_spawn_area({(5, 5), (9, 9)}, set())), 25)
        self.assertEqual(_spawn_area({(5, 5)}, {(5, 5)}), {(5, 5)})  # противоречие: верим только ответу


if __name__ == "__main__":
    unittest.main()
