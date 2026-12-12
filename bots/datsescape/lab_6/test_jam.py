"""Вечная пробка collision: общий скрытый люк обрывает оба пути на одной клетке при равной длине."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as bot_config  # noqa: E402
from planner import MapMemory, _break_jam, plan_moves_with_paths  # noqa: E402
from test_rails import DIRS, SIZE, mouse, rect  # noqa: E402

HATCH = (14, 40)
FLOOR = rect(12, 40, 42, 40) | rect(38, 38, 42, 42) | rect(12, 41, 12, 46) | rect(12, 34, 12, 39) | rect(4, 40, 11, 40)


class World:
    """Правила конца хода: обрыв на готовой ловушке, общий конец — длинный путь короче, при равенстве оба."""

    def __init__(self, mice, hatch=HATCH):
        self.mice, self.hatch, self.mem, self.turn, self.moves, self.ready = mice, hatch, MapMemory(), 0, [], 0
        self.jam = self.longest = 0

    def step(self):
        self.turn += 1
        walls = {(x + dx, y + dy) for x, y in FLOOR for dx, dy in DIRS.values()} - FLOOR
        state = {"roundId": "jam", "turnNo": self.turn, "size": [SIZE, SIZE], "mice": [dict(m) for m in self.mice],
                 "cells": [list(c) for c in FLOOR], "walls": [list(c) for c in walls], "moves": self.moves}
        cmds = {c["id"]: c for c in plan_moves_with_paths(state, self.mem)[0]["mice"]}
        pos = {m["id"]: tuple(m["position"]) for m in self.mice}
        paths, why = {}, {}
        for i in pos:
            p = [tuple(c) for c in cmds.get(i, {}).get("path", ())]
            if self.hatch in p and self.turn >= self.ready:
                p = p[:p.index(self.hatch) + 1]
            paths[i] = p
        while True:
            ends = {}
            for i, p in paths.items():
                ends.setdefault(p[-1] if p else pos[i], []).append(i)
            cut = []
            for g in ends.values():
                n = min(len(paths[i]) for i in g)
                tie = sum(len(paths[i]) == n for i in g) > 1
                cut += [i for i in g if len(g) > 1 and paths[i] and (len(paths[i]) > n or tie)]
            if not cut:
                break
            for i in cut:
                paths[i].pop()
                why[i] = "collision"
        self.moves = []
        for m in list(self.mice):
            i = m["id"]
            if paths[i]:
                m["position"] = list(paths[i][-1])
                if paths[i][-1] == self.hatch and self.turn >= self.ready:
                    m["hp"], why[i], self.ready = m["hp"] - 50, "trap", self.turn + 5
            self.moves.append({"mouseId": i, "steps": len(paths[i]), "reason": why.get(i), "position": m["position"]})
        self.jam = self.jam + 1 if any(v["reason"] == "collision" and not v["steps"] for v in self.moves) else 0
        self.longest = max(self.longest, self.jam)
        self.mice = [m for m in self.mice if m["hp"] > 0 and max(abs(m["position"][0] - 40), abs(m["position"][1] - 40)) > 2]


class JamTests(unittest.TestCase):
    def setUp(self):
        bot_config.configure("")

    def run_world(self, *mice):
        w = World(list(mice))
        for _ in range(40):
            w.step()
        return w

    def test_two_mice_meet_at_hidden_hatch(self):
        w = self.run_world(mouse("a", (12, 41), coins=5), mouse("b", (12, 39), coins=5))
        self.assertLessEqual(w.longest, 2)
        self.assertEqual(w.mice, [])  # обе дошли до выхода

    def test_queue_behind_the_pair(self):
        w = self.run_world(*(mouse(i, p, coins=5) for i, p in zip("abcd", ((12, 41), (12, 39), (12, 42), (12, 38)))))
        self.assertLessEqual(w.longest, 3)
        self.assertEqual(w.mice, [])


def move(mid, steps=0, reason="collision"):
    return {"mouseId": mid, "steps": steps, "reason": reason}


class BreakJamTests(unittest.TestCase):
    def setUp(self):
        self.mem = MapMemory()

    def cmds(self, **paths):
        return [{"id": i, "path": p} for i, p in paths.items()]

    def go(self, mice, commands, turns=2, hot=()):
        for t in range(1, turns + 1):
            self.mem.update({"roundId": "r", "turnNo": t, "mice": mice, "moves": [move(m["id"]) for m in mice]})
        drawn = {c["id"]: [] for c in commands}
        _break_jam(mice, commands, drawn, self.mem, set(hot))
        return {c["id"]: c for c in commands}, drawn

    def test_one_collision_is_ordinary_traffic(self):
        mice = [mouse("a", (5, 5)), mouse("b", (7, 5))]
        got, _ = self.go(mice, self.cmds(a=[[6, 5]], b=[[6, 5]]), turns=1)
        self.assertTrue(all("path" in c for c in got.values()))

    def test_only_healthy_mouse_goes_and_others_look(self):
        mice = [mouse("a", (5, 5), hp=50), mouse("b", (7, 5))]
        got, drawn = self.go(mice, self.cmds(a=[[6, 5], [6, 6]], b=[[6, 5], [6, 6], [6, 7]]))
        self.assertEqual(got["a"], {"id": "a", "facing": "right"})
        self.assertIn("path", got["b"])
        self.assertEqual(set(drawn), {"b"})

    def test_rear_mouse_does_not_lead(self):
        mice = [mouse("rear", (4, 5)), mouse("a", (5, 5), hp=50), mouse("b", (7, 5), hp=50)]
        got, _ = self.go(mice, self.cmds(rear=[[5, 5]], a=[[6, 5], [6, 6]], b=[[6, 5], [6, 6]]))
        self.assertIn("facing", got["rear"])
        self.assertEqual(sum("path" in c for c in got.values()), 1)

    def test_lone_mouse_yields_and_looks(self):
        got, _ = self.go([mouse("a", (5, 5))], self.cmds(a=[[5, 4]]))
        self.assertEqual(got["a"], {"id": "a", "facing": "up"})

    def test_mouse_under_ball_leaves_first(self):
        mice = [mouse("a", (5, 5), hp=50), mouse("b", (7, 5))]
        got, _ = self.go(mice, self.cmds(a=[[6, 5], [6, 6]], b=[[6, 5], [6, 6], [6, 7]]), hot=[(5, 5)])
        self.assertIn("path", got["a"])

    def test_streak_breaks_on_any_other_answer(self):
        m = [mouse("a", (5, 5))]
        for t, mv in enumerate((move("a"), move("a", 2), move("a")), 1):
            self.mem.update({"roundId": "r", "turnNo": t, "mice": m, "moves": [mv]})
        self.assertEqual(self.mem.jammed, {"a": 1})
        self.mem.update({"roundId": "r", "turnNo": 4, "mice": m, "moves": []})
        self.assertEqual(self.mem.jammed, {})


if __name__ == "__main__":
    unittest.main()
