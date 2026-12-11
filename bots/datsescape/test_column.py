from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import column  # noqa: E402
import config as bot_config  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402


def mouse(mid, pos, hp=100, cheese=0, coins=0, cap=0, speed=5):
    return {
        "id": mid, "position": list(pos), "facing": "right", "speed": speed, "hp": hp,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": {"boots": 0, "belt": 0, "armor": 0, "cap": cap},
    }


class ColumnTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = bot_config.flags_dict()
        bot_config.configure("all=0,column=1")

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(bot_config.FLAGS, k, v)


class ScoutSelectionTests(ColumnTestBase):
    def _mem(self) -> MapMemory:
        mem = MapMemory()
        mem.round_id = "r"
        mem.exit_pos = (100, 0)
        return mem

    def test_prefers_cap_then_cheese_and_stays_stable(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), cheese=1), mouse("c", (2, 0), cap=1)]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["c"])
        # Кепку потеряли (удар поглощён, HP цел) и порядок перемешан — разведчик тот же
        mice2 = [mouse("b", (1, 0), cheese=1), mouse("c", (3, 0)), mouse("a", (0, 0))]
        plan = column.plan_turn(mice2, mem, 2)
        self.assertEqual(plan.scouts, ["c"])
        self.assertEqual(plan.followers, {"a", "b"})

    def test_rotates_after_damage_to_full_hp_mouse(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), cheese=1), mouse("c", (2, 0))]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["b"])
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), hp=50, cheese=1), mouse("c", (2, 0))]
        self.assertEqual(column.plan_turn(mice, mem, 2).scouts, ["c"])  # ближе к выходу из полных
        # Подлечившийся b не отбирает роль у неповреждённого c
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), hp=100), mouse("c", (2, 0))]
        self.assertEqual(column.plan_turn(mice, mem, 3).scouts, ["c"])

    def test_no_full_hp_picks_healthiest_with_cheese_else_healthiest(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0), hp=90), mouse("b", (1, 0), hp=70, cheese=1), mouse("c", (2, 0), hp=60, cheese=2)]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["b"])
        mem2 = self._mem()
        mice = [mouse("a", (0, 0), hp=90), mouse("b", (1, 0), hp=70)]
        plan = column.plan_turn(mice, mem2, 1)
        # Без полного HP и без сыра разведчик — самая здоровая мышь (иначе отряд стоит, живой test-12)
        self.assertEqual(plan.scouts, ["a"])
        self.assertEqual(plan.followers, {"b"})

    def test_two_scouts_for_big_squad(self) -> None:
        mem = self._mem()
        mice = [mouse(f"m{i}", (i, 0)) for i in range(8)]
        self.assertEqual(len(column.plan_turn(mice, mem, 1).scouts), 2)
        mice = [mouse(f"m{i}", (i, 0)) for i in range(5)]
        self.assertEqual(len(column.plan_turn(mice, self._mem(), 1).scouts), 1)


class FollowerMovementTests(ColumnTestBase):
    def _corridor_state(self, mice, turn=50):
        # Длинный коридор y=0..2, x=0..40; выход далеко справа (центр 455,455)
        return {
            "roundId": "r-col", "turnNo": turn, "mapSize": [911, 911],
            "cells": [[x, y] for x in range(0, 41) for y in range(0, 3)],
            "mice": mice,
        }

    def _mem(self, safe) -> MapMemory:
        mem = MapMemory()
        mem.round_id = "r-col"
        mem.verified_safe.update(safe)
        return mem

    def test_followers_never_step_into_fog_or_unverified(self) -> None:
        trail = {(x, 1) for x in range(0, 16)}
        mem = self._mem(trail)
        mice = [mouse("s", (15, 1), cap=1)] + [mouse(f"f{i}", (i, 1)) for i in range(4)]
        for turn in range(50, 56):
            st = self._corridor_state(mice, turn)
            cmd, paths = plan_moves_with_paths(st, mem)
            layer = set(mem.verified_safe)
            self.assertEqual(mem.mouse_roles["s"], "SCOUT")
            for mid, p in paths.items():
                if mid == "s":
                    continue
                self.assertEqual(mem.mouse_roles[mid], "FOLLOWER")
                for cell in p[1:]:
                    self.assertIn(tuple(cell), layer, f"{mid} stepped off safe layer at {cell}")
            # Применяем ходы: мыши встают в концы путей; шаги разведчика становятся проверенными
            new = []
            for m in mice:
                p = paths.get(m["id"])
                if p:
                    for cell in p[1:]:
                        mem.verified_safe.add(tuple(cell))
                    m = dict(m, position=p[-1])
                new.append(m)
            mice = new

    def test_followers_make_progress_toward_scout(self) -> None:
        trail = {(x, 1) for x in range(0, 31)}
        mem = self._mem(trail)
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1)), mouse("f1", (1, 1))]
        _, paths = plan_moves_with_paths(self._corridor_state(mice), mem)
        for mid in ("f0", "f1"):
            self.assertEqual(len(paths[mid]) - 1, 5, f"{mid} should use full speed along the trail")
            self.assertGreater(paths[mid][-1][0], paths[mid][0][0])

    def test_follower_picks_loot_on_layer(self) -> None:
        trail = {(x, 1) for x in range(0, 31)}
        mem = self._mem(trail)
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1))]
        st = self._corridor_state(mice)
        st["coins"] = [[3, 1, 1], [3, 2, 1]]  # (3,2) не проверена — но (3,1) ближе по слою
        cmd, paths = plan_moves_with_paths(st, mem)
        self.assertEqual(paths["f0"][-1], [3, 1])

    def test_no_duplicate_endpoints_multi_mouse(self) -> None:
        # Плотная куча из 8 мышей в маленьком безопасном пятне + рядом лут
        safe = {(x, y) for x in range(0, 5) for y in range(0, 3)}
        mem = self._mem(safe)
        mice = [mouse(f"m{i}", (i % 4, i // 4), hp=100 if i % 3 else 60, cheese=i % 2) for i in range(8)]
        for turn in range(50, 58):
            st = self._corridor_state(mice, turn)
            st["coins"] = [[4, 1, 1], [4, 2, 1], [5, 1, 1]]
            cmd, paths = plan_moves_with_paths(st, mem)
            ends = []
            for m in mice:
                p = paths.get(m["id"])
                ends.append(tuple(p[-1]) if p else tuple(m["position"]))
            self.assertEqual(len(ends), len(set(ends)), f"turn {turn}: duplicate endpoints {ends}")
            new = []
            for m in mice:
                p = paths.get(m["id"])
                if p:
                    for cell in p[1:]:
                        mem.verified_safe.add(tuple(cell))
                    m = dict(m, position=p[-1])
                new.append(m)
            mice = new

    def test_respects_safe_layer_override(self) -> None:
        trail = {(x, 1) for x in range(0, 31)}
        mem = self._mem(trail)
        # C сказал, что безопасен только участок x<=2: ведомый дальше не идёт
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1))]
        st = self._corridor_state(mice)
        mem.update(st)
        override = {(x, 1) for x in range(0, 3)}
        mem.safe_layer_override = override
        plan = column.plan_turn(mice, mem, 50)
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertTrue(path)
        self.assertTrue(all(c in override for c in path))

    def test_legacy_flag_keeps_legacy_roles(self) -> None:
        bot_config.FLAGS.column = False
        mem = self._mem(set())
        mice = [mouse(f"m{i}", (i, 1)) for i in range(4)]
        plan_moves_with_paths(self._corridor_state(mice), mem)
        self.assertNotIn("FOLLOWER", set(mem.mouse_roles.values()))


if __name__ == "__main__":
    unittest.main()
