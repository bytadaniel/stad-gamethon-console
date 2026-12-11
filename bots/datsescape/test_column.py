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


class LeashTests(ColumnTestBase):
    def _mem(self) -> MapMemory:
        mem = MapMemory()
        mem.round_id = "r-leash"
        mem.exit_pos = (455, 455)
        mem.cells.update((x, y) for x in range(0, 61) for y in range(0, 3))
        return mem

    def _plan(self, mem, scout_pos, follower_pos):
        mice = [mouse("s", scout_pos, cap=1)] + [mouse(f"f{i}", p) for i, p in enumerate(follower_pos)]
        plan = column.plan_turn(mice, mem, 10)
        self.assertEqual(plan.scouts, ["s"])
        return plan

    def test_trims_path_to_leash(self) -> None:
        mem = self._mem()
        plan = self._plan(mem, (8, 1), [(0, 1), (1, 1)])
        path = [(x, 1) for x in range(9, 14)]
        out = column.leash_trim(plan, "s", list(path), mem)
        # ближайший ведомый в (1,1): последняя допустимая клетка — x=11
        self.assertEqual(out, [(9, 1), (10, 1), (11, 1)])

    def test_waits_when_beyond_leash(self) -> None:
        mem = self._mem()
        plan = self._plan(mem, (30, 1), [(0, 1)])
        self.assertEqual(column.leash_trim(plan, "s", [(x, 1) for x in range(31, 36)], mem), [])
        # шаг назад к ведомым, вернувшийся в радиус поводка, разрешён
        back = [(x, 1) for x in range(29, 9, -1)][:20]
        self.assertEqual(column.leash_trim(plan, "s", back, mem)[-1], (10, 1))

    def test_no_effect_within_leash_or_without_followers(self) -> None:
        mem = self._mem()
        plan = self._plan(mem, (2, 1), [(0, 1)])
        path = [(x, 1) for x in range(3, 8)]
        self.assertEqual(column.leash_trim(plan, "s", list(path), mem), path)
        solo = column.plan_turn([mouse("s", (30, 1))], self._mem(), 10)
        self.assertEqual(column.leash_trim(solo, "s", list(path), mem), path)
        self.assertEqual(column.leash_trim(None, "s", list(path), mem), path)

    def test_leash_released_when_followers_cannot_close(self) -> None:
        mem = self._mem()
        plan = self._plan(mem, (30, 1), [(0, 1)])
        path = [(31, 1)]
        for _ in range(column.LEASH_STALL_TURNS):
            self.assertEqual(column.leash_trim(plan, "s", list(path), mem), [])
        self.assertEqual(column.leash_trim(plan, "s", list(path), mem), path)

    def test_planner_scout_held_and_followers_close_gap(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-col"
        mem.verified_safe.update((x, 1) for x in range(0, 31))
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1)), mouse("f1", (1, 1))]
        st = {
            "roundId": "r-col", "turnNo": 50, "mapSize": [911, 911],
            "cells": [[x, y] for x in range(0, 41) for y in range(0, 3)], "mice": mice,
        }
        _, paths = plan_moves_with_paths(st, mem)
        self.assertNotIn("s", {m for m, p in paths.items() if len(p) > 1}, "scout beyond leash must wait")
        for mid, start in (("f0", 0), ("f1", 1)):
            self.assertEqual(paths[mid][-1][0] - start, 5, f"{mid} closes the gap at full speed")

    def test_follower_catch_up_ignores_exit_pull_and_far_loot(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-col"
        mem.exit_pos = (0, 455)  # выход «позади-сбоку»: без догонялок тянул бы в сторону
        mem.verified_safe.update((x, 1) for x in range(0, 31))
        mem.verified_safe.update((5, y) for y in range(1, 3))
        mem.cells.update(mem.verified_safe)
        mem.coins[(5, 2)] = 1  # лут в 5 шагах — при догонялках не берём
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1))]
        plan = column.plan_turn(mice, mem, 50)
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertNotIn((5, 2), path)
        self.assertEqual(path[-1][1], 1)
        self.assertGreaterEqual(path[-1][0], 29)


if __name__ == "__main__":
    unittest.main()
