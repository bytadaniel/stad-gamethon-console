"""Exercise the network runner with the actual cp_2 planner, without HTTP."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import bot


def arena(round_id="round", turn=1):
    return {
        "roundId": round_id,
        "turnNo": turn,
        "nextTurnIn": 1.33,
        "size": [900, 900],
        "cells": [[x, 20] for x in range(10, 22)],
        "walls": [],
        "mice": [{"id": "m1", "position": [10, 20], "hp": 100}],
    }


class RuntimeTests(unittest.TestCase):
    def test_existing_round_log_restores_and_runner_sends_and_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round.jsonl"
            path.write_text(json.dumps(arena()) + "\n", encoding="utf-8")
            args = bot.parse_args(["--token", "offline", "--output", str(path), "--once"])
            calls = []

            def request(client, method, route, payload=None):
                calls.append((method, route, payload))
                if route == "/api/arena":
                    return arena(turn=2), None
                if route == "/api/rounds":
                    return {"rounds": []}, None
                return {"errors": []}, None

            output, errors = io.StringIO(), io.StringIO()
            with patch.object(bot.KeepAliveClient, "request_json", request), \
                    patch.object(bot.RateLimiter, "acquire"), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                bot.run_bot(args)
            self.assertEqual(errors.getvalue(), "")
            self.assertIn("restored=1", output.getvalue())
            sent = [payload for method, route, payload in calls if method == "POST"]
            self.assertEqual(len(sent), 1)
            self.assertTrue(sent[0]["mice"])
            frames = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[-1]["turnNo"], 2)
            self.assertIn("bot_paths", frames[-1])
            self.assertEqual(frames[-1]["bot_command"], sent[0])
            self.assertTrue(frames[-1]["bot_command_accepted"])

    def test_hydration_skips_other_rounds_and_partial_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round.jsonl"
            wanted = arena()
            wanted["walls"] = [[17, 21]]
            other = arena("different")
            other["walls"] = [[18, 21]]
            path.write_text("\n".join([json.dumps(other), "null", json.dumps(wanted), '{"roundId":']), encoding="utf-8")
            memory = bot.MapMemory()
            self.assertEqual(bot.hydrate_map_memory(memory, path, "round"), 1)
            self.assertIn((17, 21), memory.walls)
            self.assertNotIn((18, 21), memory.walls)

    def test_new_round_uses_fresh_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            args = bot.parse_args(["--token", "offline", "--output", str(Path(directory) / "start.jsonl")])
            observations = iter([arena("first"), arena("second")])
            memories = []

            def request(client, method, route, payload=None):
                return (next(observations) if route == "/api/arena" else {"rounds": []}), None

            def plan(state, memory):
                memories.append(memory)
                if len(memories) == 1:
                    memory.walls.add((99, 99))
                else:
                    self.assertNotIn((99, 99), memory.walls)
                    raise KeyboardInterrupt
                return {"mice": []}, {}

            with patch.object(bot.KeepAliveClient, "request_json", request), \
                    patch.object(bot.RateLimiter, "acquire"), patch.object(bot.time, "sleep"), \
                    patch.object(bot, "plan_moves_with_paths", plan), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                bot.run_bot(args)
            self.assertIsNot(memories[0], memories[1])

    def test_spawn_feedback_blocks_first_unwalked_cell_and_invalidates_routes(self):
        memory = bot.MapMemory()
        memory.locked_paths["other"] = ((807, 418), [(807, 418)], 10)
        memory.remember_command({"mice": [{"id": "m1", "path": [[803, 418], [804, 418], [805, 418], [806, 418], [807, 418]]}]}, 271)
        state = arena(turn=272)
        state["moves"] = [{"mouseId": "m1", "reason": "spawn", "steps": 4}]
        state["cells"].append([807, 418])
        memory.update(state)
        self.assertIn((807, 418), memory.walls)
        self.assertNotIn((806, 418), memory.walls)
        self.assertIn((806, 418), memory.safe_walked)
        self.assertNotIn((807, 418), memory.frontiers)
        self.assertEqual(memory.locked_paths, {})

    def test_collision_and_stale_feedback_do_not_create_walls(self):
        for reason, turn in [("collision", 2), ("spawn", 3)]:
            with self.subTest(reason=reason):
                memory = bot.MapMemory()
                memory.remember_command({"mice": [{"id": "m1", "path": [[11, 20]]}]}, 1)
                state = arena(turn=turn)
                state["moves"] = [{"mouseId": "m1", "reason": reason, "steps": 0}]
                memory.update(state)
                self.assertNotIn((11, 20), memory.walls)

    def test_restored_command_retains_spawn_obstacle_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round.jsonl"
            first = arena()
            first["bot_command"] = {"mice": [{"id": "m1", "path": [[11, 20]]}]}
            second = arena(turn=2)
            second["moves"] = [{"mouseId": "m1", "reason": "spawn", "steps": 0}]
            path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
            memory = bot.MapMemory()
            self.assertEqual(bot.hydrate_map_memory(memory, path, "round"), 2)
            self.assertIn((11, 20), memory.walls)

    def test_snapshot_persists_full_ram_memory_across_restarts(self):
        with tempfile.TemporaryDirectory() as directory:
            out_path = Path(directory) / "round.jsonl"
            snap_path = bot.memory_snapshot_path(Path(directory), "r-42")

            memory1 = bot.MapMemory()
            st1 = arena("r-42", turn=5)
            st1["traps"] = [{"position": [14, 20], "type": "pit"}, {"position": [16, 20], "type": "ball", "facing": "left"}]
            st1["moves"] = [{"mouseId": "m1", "reason": "trap", "alive": False, "position": [15, 20]}]
            memory1.update(st1)
            bot.save_memory_snapshot(snap_path, memory1, "r-42")
            self.assertTrue(snap_path.exists())

            memory2 = bot.MapMemory()
            restored = bot.load_memory_snapshot(snap_path, memory2, "r-42")
            self.assertEqual(restored, 5)
            self.assertIn((14, 20), memory2.pits)
            self.assertIn((15, 20), memory2.suspected_pits)
            self.assertEqual(len(memory2.tracked_balls), 1)
            self.assertEqual(memory2.tracked_balls[0]["pos"], (16, 20))

            # Wrong round_id must not load snapshot from another round
            memory3 = bot.MapMemory()
            self.assertEqual(bot.load_memory_snapshot(snap_path, memory3, "r-other"), 0)
            self.assertEqual(memory3.pits, set())


if __name__ == "__main__":
    unittest.main()
