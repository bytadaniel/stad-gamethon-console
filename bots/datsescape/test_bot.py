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


if __name__ == "__main__":
    unittest.main()
