from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from planner import MapMemory, plan_moves_with_paths  # noqa: E402


class DatsEscapeBotTests(unittest.TestCase):
    def test_moves_toward_coin_and_avoids_walls(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-1",
            "turnNo": 12,
            "nextTurnIn": 1.2,
            "cells": [[x, y] for x in range(0, 6) for y in range(0, 6)],
            "walls": [[1, 0], [1, 1]],
            "coins": [[2, 0, 3]],
            "mice": [
                {
                    "id": "m-1",
                    "position": [0, 0],
                    "facing": "right",
                    "speed": 6,
                    "hp": 100,
                    "pocket": {"coins": 0, "cheese": 0},
                }
            ],
        }
        cmd, paths = plan_moves_with_paths(state, mem)
        self.assertEqual(cmd["roundId"], "r-1")
        self.assertEqual(cmd["turnNo"], 12)
        self.assertEqual(len(cmd["mice"]), 1)
        step_path = cmd["mice"][0]["path"]
        self.assertNotIn([1, 0], step_path)
        self.assertEqual(step_path[-1], [2, 0])
        self.assertIn("m-1", paths)
        self.assertEqual(paths["m-1"][-1], [2, 0])

    def test_heals_when_low_hp_and_has_cheese(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-1",
            "turnNo": 15,
            "cells": [[0, 0]],
            "mice": [
                {
                    "id": "m-1",
                    "position": [0, 0],
                    "facing": "up",
                    "speed": 5,
                    "hp": 40,
                    "pocket": {"coins": 1, "cheese": 1},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        self.assertEqual(cmd["mice"][0], {"id": "m-1", "heal": 1})

    def test_evacuates_to_center_when_full_coins(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-1",
            "turnNo": 50,
            "cells": [[x, 0] for x in range(0, 5)],
            "coins": [[4, 0, 1]],
            "mice": [
                {
                    "id": "m-1",
                    "position": [3, 0],
                    "facing": "right",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 5, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        self.assertEqual(cmd["mice"][0]["path"][-1], [0, 0])

    def test_spawn_pocket_frontier_no_self_collision(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in (177, 178, 179) for y in (110, 111)]
        walls = [
            [176, 109], [177, 109], [178, 109], [179, 109], [180, 109],
            [176, 110], [180, 110],
            [176, 111], [180, 111],
        ]
        mice = [
            {"id": "m1", "position": [177, 110], "facing": "up", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            {"id": "m2", "position": [177, 111], "facing": "up", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            {"id": "m3", "position": [178, 110], "facing": "up", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            {"id": "m4", "position": [178, 111], "facing": "up", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            {"id": "m5", "position": [179, 111], "facing": "up", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
        ]
        state = {
            "roundId": "r-1",
            "turnNo": 72,
            "cells": cells,
            "walls": walls,
            "mice": mice,
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        moved = [c for c in cmd["mice"] if c.get("path")]
        self.assertGreaterEqual(len(moved), 3)
        # Ни одна мышь не должна шагать на клетку, занятую другой мышью до её ухода
        dests = [tuple(c["path"][-1]) for c in moved]
        self.assertEqual(len(dests), len(set(dests)))
        # Передние мыши на y=111 должны шагнуть в неизвестность (y=112)
        self.assertTrue(any(d[1] == 112 for d in dests))


if __name__ == "__main__":
    unittest.main()
