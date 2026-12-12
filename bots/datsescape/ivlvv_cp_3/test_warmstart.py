from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import warmstart  # noqa: E402
from planner import MapMemory  # noqa: E402


def frame(rid, turn, pos, cells, bot_paths=None, moves=None):
    return {"roundId": rid, "turnNo": turn, "size": [41, 41], "cells": cells, "walls": [],
            "mice": [{"id": "m", "position": list(pos), "hp": 100, "facing": "right",
                      "pocket": {"coins": 0, "cheese": 0}, "equipment": {}}],
            "bot_paths": bot_paths or {}, "moves": moves or []}


class WarmStartTests(unittest.TestCase):
    def test_restores_map_from_logs_of_any_bot(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "botA").mkdir()
            (root / "botB").mkdir()
            row = [[x, 5] for x in range(0, 12)]
            fa = [frame("r1", 10, (2, 5), row[:6], {"m": [[2, 5], [3, 5], [4, 5]]})]
            fb = [frame("r1", 11, (4, 5), row, moves=[{"mouseId": "m", "steps": 2, "position": [4, 5], "reason": None}])]
            other = [frame("r0", 11, (0, 0), [[0, 0]])]
            (root / "botA" / "x.jsonl").write_text("\n".join(json.dumps(f) for f in fa) + "\n")
            (root / "botB" / "y.jsonl").write_text("\n".join(json.dumps(f) for f in fb) + "\n")
            (root / "botB" / "old.jsonl").write_text("\n".join(json.dumps(f) for f in other) + "\n")
            mem = MapMemory()
            n = warmstart.warm_start(mem, root, "r1", before_turn=12)
            self.assertEqual(n, 2)
            self.assertEqual(len(mem.cells), 12)
            self.assertNotIn((0, 0), mem.walls)
            self.assertIn((3, 5), mem.verified_safe)  # пройдено по bot_paths прошлого кадра

    def test_ignores_turns_at_or_after_current(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.jsonl").write_text(json.dumps(frame("r1", 20, (1, 1), [[1, 1]])) + "\n")
            self.assertEqual(warmstart.collect_frames(root, "r1", before_turn=20), [])


if __name__ == "__main__":
    unittest.main()
