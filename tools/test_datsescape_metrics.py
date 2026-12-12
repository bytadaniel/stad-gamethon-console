"""Unit tests for datsescape_metrics on tiny synthetic replays.

Run: python3 -m unittest discover -s tools
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datsescape_metrics as dm  # noqa: E402

RID = "r1"


def mouse(mid, x, y, hp=100, coins=0):
    return {"id": mid, "position": [x, y], "facing": "up", "hp": hp, "speed": 5,
            "immunityTurns": 0, "dashCooldown": 0, "pocket": {"cheese": 0, "coins": coins},
            "equipment": {"boots": 0, "belt": 0, "armor": 0, "cap": 0}}


def move(mid, x, y, steps=1, reason=None, alive=True, action="move"):
    m = {"mouseId": mid, "action": action, "requested": max(steps, 1), "steps": steps,
         "completed": reason is None, "alive": alive, "position": [x, y], "facing": "up"}
    if reason:
        m["reason"] = reason
    return m


def frame(turn, mice, moves=(), rid=RID, **extra):
    f = {"roundId": rid, "turnNo": turn, "nextTurnIn": 1.0, "size": [911, 911],
         "mice": list(mice), "moves": list(moves), "bot_paths": {}}
    f.update(extra)
    return f


def total(frames):
    return dm.analyze_frames(frames)["total"]


class DeathClassification(unittest.TestCase):
    def test_hatch_death(self):
        r = total([
            frame(1, [mouse("a", 100, 100, hp=50, coins=2)]),
            frame(2, [], [move("a", 101, 100, reason="trap", alive=False)]),
        ])
        self.assertEqual(r["deaths_by_cause"]["hatch"], 1)
        self.assertEqual(r["hp_before_lethal"], {50: 1})
        self.assertEqual(r["coins_lost"], 2)
        self.assertEqual(r["hatch_triggers"], 1)

    def test_ball_death_via_trap_event(self):
        r = total([
            frame(1, [mouse("a", 100, 100, hp=25)]),
            frame(2, [], [move("a", 101, 100, reason="trap", alive=False)],
                  trapEvents=[{"mouseId": "a", "position": [101, 100], "type": "ball"}]),
        ])
        self.assertEqual(r["deaths_by_cause"]["ball"], 1)

    def test_trap_death_from_high_hp_is_ball(self):
        # a hatch (50%) cannot kill a 75-hp mouse, so it must have been a ball
        r = total([
            frame(1, [mouse("a", 100, 100, hp=75)]),
            frame(2, [], [move("a", 101, 100, reason="trap", alive=False)]),
        ])
        self.assertEqual(r["deaths_by_cause"]["ball"], 1)

    def test_combat_death(self):
        enemy = [{"id": "e", "position": [102, 100], "hp": 100}]
        r = total([
            frame(1, [mouse("a", 100, 100, hp=20)], enemy=enemy),
            frame(2, [], [move("a", 100, 100, steps=0, reason="dead", alive=False)]),
        ])
        self.assertEqual(r["deaths_by_cause"]["combat"], 1)

    def test_unknown_when_vanished_without_record(self):
        r = total([
            frame(1, [mouse("a", 100, 100), mouse("b", 300, 300)]),
            frame(3, [mouse("b", 300, 301)]),  # turn 2 skipped, 'a' gone
        ])
        self.assertEqual(r["deaths_by_cause"]["unknown"], 1)
        self.assertEqual(r["deaths_unrecorded"], 1)


class NonLethalHits(unittest.TestCase):
    def test_hit_causes_and_repeat_ball(self):
        r = total([
            frame(1, [mouse("a", 100, 100)]),
            frame(2, [mouse("a", 101, 100, hp=50)], [move("a", 101, 100, reason="trap")]),  # hatch
            frame(3, [mouse("a", 101, 100, hp=100)], [move("a", 101, 100, 0, action="heal")]),
            frame(4, [mouse("a", 103, 100, hp=25)], [move("a", 103, 100, 2)]),  # ball (75)
            frame(5, [mouse("a", 103, 100, hp=100)], [move("a", 103, 100, 0, action="heal")]),
            frame(6, [mouse("a", 105, 100, hp=25)], [move("a", 105, 100, 2)]),  # ball again
            frame(7, [mouse("a", 105, 100, hp=5)], [move("a", 105, 100, 0)]),  # dash 20 -> combat
        ])
        self.assertEqual(r["hits_by_cause"]["hatch"], 1)
        self.assertEqual(r["hits_by_cause"]["ball"], 2)
        self.assertEqual(r["hits_by_cause"]["combat"], 1)
        self.assertEqual(r["repeat_ball_hits"], 1)
        self.assertEqual(r["deaths"], 0)
        self.assertEqual(r["lives_censored"], 1)


class Evacuation(unittest.TestCase):
    def test_vanish_near_centre_is_evacuation(self):
        r = total([
            frame(1, [mouse("a", 450, 455, coins=3), mouse("b", 100, 100)]),
            frame(2, [mouse("a", 454, 455, coins=3), mouse("b", 100, 101)],
                  [move("a", 454, 455, 4), move("b", 100, 101)]),
            frame(3, [mouse("b", 100, 102)], [move("a", 456, 455, 2), move("b", 100, 102)]),
        ])
        self.assertEqual(r["evacuations"], 1)
        self.assertEqual(r["coins_delivered"], 3)
        self.assertEqual(r["deaths"], 0)
        self.assertEqual(r["sortie_min_dist_min"], 1)

    def test_vanish_far_from_centre_is_death(self):
        r = total([
            frame(1, [mouse("a", 440, 455)]),
            frame(2, [], [move("a", 445, 455, 5)]),
        ])
        self.assertEqual(r["evacuations"], 0)
        self.assertEqual(r["deaths"], 1)

    def test_center_override(self):
        frames = [frame(1, [mouse("a", 100, 100)]), frame(2, [], [move("a", 101, 100)])]
        self.assertEqual(dm.analyze_frames(frames, center=(100, 100))["total"]["evacuations"], 1)


class SortiesAndRounds(unittest.TestCase):
    def test_respawn_and_rounds_and_file_io(self):
        frames = [
            frame(1, [mouse("a", 10, 10)]),
            frame(2, [], [move("a", 11, 10, reason="trap", alive=False)]),
            frame(3, []),
            frame(4, [mouse("a", 10, 10)]),  # same id reused on respawn
            frame(5, [mouse("a", 11, 10, coins=1)], [move("a", 11, 10)]),
            frame(1, [mouse("x", 10, 10)], rid="r2"),
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write("\n".join(json.dumps(f) for f in frames))
            path = fh.name
        try:
            res = dm.analyze(path)
        finally:
            os.unlink(path)
        self.assertEqual([r["roundId"] for r in res["rounds"]], ["r1", "r2"])
        r1 = res["rounds"][0]
        self.assertEqual(r1["sorties"], 2)
        self.assertEqual(r1["lives"], 2)
        self.assertEqual(r1["coins_picked"], 1)
        self.assertEqual(r1["mean_lifetime"], 1)
        self.assertEqual(res["total"]["sorties"], 3)

    def test_long_gap_and_version_flip_split_round(self):
        res = dm.analyze_frames([
            frame(1, [mouse("a", 10, 10)]),
            frame(100, [mouse("a", 50, 50)]),  # 99-turn gap => new segment
            frame(101, [mouse("a", 51, 50)], [move("a", 51, 50)], bot_roles={"a": "CARRIER"}),
        ])
        self.assertEqual([r["roundId"] for r in res["rounds"]], ["r1", "r1@100", "r1@101"])
        self.assertEqual([r["bot_version"] for r in res["rounds"]], ["old", "old", "new"])
        self.assertEqual(res["total"]["deaths"], 0)

    def test_steps_idle_and_reason_share(self):
        r = total([
            frame(1, [mouse("a", 10, 10), mouse("b", 20, 20)],
                  bot_paths={"a": [[10, 10], [11, 10], [12, 10]]}),
            frame(2, [mouse("a", 12, 10), mouse("b", 20, 20)],
                  [move("a", 12, 10, 2), move("b", 20, 20, 0, reason="wall")]),
        ])
        self.assertAlmostEqual(r["steps_per_turn"], 1.0)
        self.assertAlmostEqual(r["idle_share"], 0.5)
        self.assertAlmostEqual(r["reason_share"]["wall"], 0.5)
        self.assertEqual(r["distinct_cells"], 4)  # (10,10) (11,10) (12,10) (20,20)


if __name__ == "__main__":
    unittest.main()
