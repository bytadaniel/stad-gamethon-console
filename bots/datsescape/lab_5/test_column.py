from __future__ import annotations

import sys
import unittest
import unittest.mock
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

    def test_ties_prefer_cap_then_cheese_and_stay_stable(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), cheese=1), mouse("c", (2, 0), cap=1)]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["c", "b"])
        # Кепку потеряли (удар поглощён) и порядок перемешан — разведчики те же
        mice2 = [mouse("b", (1, 0), cheese=1), mouse("c", (3, 0)), mouse("a", (0, 0))]
        plan = column.plan_turn(mice2, mem, 2)
        self.assertEqual(plan.scouts, ["c", "b"])
        self.assertEqual(plan.followers, {"a"})

    def test_five_mice_two_expendable_scouts_three_followers(self) -> None:
        mem = self._mem()
        mice = [
            mouse("rich", (0, 0), coins=3),
            mouse("full", (1, 0)),
            mouse("low", (2, 0), hp=60),
            mouse("mid", (3, 0), hp=80),
            mouse("coin1", (4, 0), hp=55, coins=1),
        ]
        plan = column.plan_turn(mice, mem, 1)
        self.assertEqual(plan.scouts, ["low", "mid"])  # без монет, меньше HP; ведущий — самый «дешёвый»
        self.assertEqual(plan.followers, {"rich", "full", "coin1"})

    def test_coin_carrier_scouts_only_without_alternative(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0), hp=60, coins=1), mouse("b", (1, 0), hp=100), mouse("c", (2, 0), hp=100)]
        self.assertEqual(set(column.plan_turn(mice, mem, 1).scouts), {"b", "c"})
        # 1 монета — разведчик, если больше некому; SCOUT_DROP_COINS монет — уже нет
        mice = [mouse("a", (0, 0), hp=60, coins=1), mouse("b", (1, 0), coins=2)]
        self.assertEqual(column.plan_turn(mice, self._mem(), 1).scouts, ["a"])

    def test_scouts_sticky_after_damage_dropped_on_coins_or_retreat(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0)), mouse("b", (1, 0), hp=90), mouse("c", (2, 0), hp=80)]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["c", "b"])
        # Урон роль не снимает, даже если теперь «дешевле» стал другой
        mice = [mouse("a", (0, 0), hp=55), mouse("b", (1, 0), hp=65), mouse("c", (2, 0), hp=30, cheese=1)]
        self.assertEqual(column.plan_turn(mice, mem, 2).scouts, ["c", "b"])
        # c набрал монеты, b ушёл в RETREAT (hp <= 50 без сыра и кепки) — замена
        mice = [mouse("a", (0, 0), hp=55), mouse("b", (1, 0), hp=40), mouse("c", (2, 0), hp=80, coins=2)]
        plan = column.plan_turn(mice, mem, 3)
        self.assertEqual(plan.scouts, ["a"])
        self.assertEqual(plan.followers, {"b", "c"})
        # Погибший разведчик заменяется
        mice = [mouse("b", (1, 0), hp=100), mouse("c", (2, 0), hp=100), mouse("d", (3, 0), hp=100)]
        self.assertEqual(len(column.plan_turn(mice, mem, 4).scouts), 2)

    def test_nobody_can_scout_fallback_prefers_one_who_can_explore(self) -> None:
        mem = self._mem()
        mice = [mouse("a", (0, 0), hp=40), mouse("b", (1, 0), hp=30), mouse("c", (2, 0), hp=100, coins=3)]
        plan = column.plan_turn(mice, mem, 1)
        # Без разведчика отряд стоит (живой test-12): берём одного — способного ходить в туман, хоть и с монетами
        self.assertEqual(plan.scouts, ["c"])
        self.assertEqual(plan.followers, {"a", "b"})
        mice = [mouse("a", (0, 0), hp=40), mouse("b", (1, 0), hp=30, coins=1)]
        self.assertEqual(column.plan_turn(mice, self._mem(), 1).scouts, ["a"])  # все в RETREAT: без монет, здоровее

    def test_scout_count_by_squad_size(self) -> None:
        # 2 мыши — оба разведчики (раньше 1 + ведомый: живой test-18, ведомый отставал и стоял)
        for n, want in ((1, 1), (2, 2), (3, 2), (5, 2), (8, 2)):
            mice = [mouse(f"m{i}", (i, 0)) for i in range(n)]
            self.assertEqual(len(column.plan_turn(mice, self._mem(), 1).scouts), want, n)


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
            self.assertEqual(sum(1 for r in mem.mouse_roles.values() if r == "SCOUT"), 2)
            for mid, p in paths.items():
                if mem.mouse_roles[mid] == "SCOUT":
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
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1), coins=column.SCOUT_DROP_COINS)]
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
        # ведомые с монетами — не разведчики, единственный разведчик s
        mice = [mouse("s", scout_pos, cap=1)] + [mouse(f"f{i}", p, coins=2) for i, p in enumerate(follower_pos)]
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

    def test_leash_released_when_gap_exactly_leash(self) -> None:
        # живой test-16: разведчик ровно на границе поводка, ведомые не могут подойти — стоял весь раунд
        mem = self._mem()
        plan = self._plan(mem, (column.LEASH, 1), [(0, 1)])
        path = [(column.LEASH + 1, 1)]
        outs = [column.leash_trim(plan, "s", list(path), mem) for _ in range(column.LEASH_STALL_TURNS + 2)]
        self.assertEqual(outs[0], [])
        self.assertEqual(outs[-1], path)

    def test_leash_released_when_follower_oscillates(self) -> None:
        # живой test-21: ведомый на качелях (разрыв 12/11/12/11...) обнулял счётчик — разведчик стоял вечно
        mem = self._mem()
        path = [(13, 1)]
        outs = []
        for i in range(2 * column.LEASH_STALL_TURNS + 2):
            plan = self._plan(mem, (12, 1), [(i % 2, 1)])
            outs.append(column.leash_trim(plan, "s", list(path), mem))
        self.assertEqual(outs[0], [])
        self.assertEqual(outs[-1], path)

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
        mice = [mouse("s", (30, 1), cap=1), mouse("f0", (0, 1), coins=column.SCOUT_DROP_COINS)]
        plan = column.plan_turn(mice, mem, 50)
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertNotIn((5, 2), path)
        self.assertEqual(path[-1][1], 1)
        self.assertGreaterEqual(path[-1][0], 29)


class TwoScoutsTests(ColumnTestBase):
    def _mem(self) -> MapMemory:
        mem = MapMemory()
        mem.round_id = "r-two"
        mem.exit_pos = (455, 455)
        mem.cells.update((x, y) for x in range(0, 61) for y in range(0, 3))
        return mem

    def _plan(self, mem, lead_pos, second_pos, follower_pos):
        mice = [mouse("s1", lead_pos, hp=60), mouse("s2", second_pos, hp=70)]
        mice += [mouse(f"f{i}", p) for i, p in enumerate(follower_pos)]
        plan = column.plan_turn(mice, mem, 10)
        self.assertEqual(plan.scouts, ["s1", "s2"])
        return plan

    def test_second_scout_has_longer_leash(self) -> None:
        mem = self._mem()
        plan = self._plan(mem, (8, 1), (8, 0), [(0, 1), (1, 1), (2, 1)])
        path = [(x, 1) for x in range(9, 14)]
        self.assertEqual(column.leash_trim(plan, "s1", list(path), mem)[-1], (12, 1))  # LEASH от (2,1)
        self.assertEqual(column.leash_trim(plan, "s2", list(path), mem), path)  # LEASH_FAR
        far = [(x, 1) for x in range(21, 26)]
        plan2 = self._plan(self._mem(), (8, 1), (20, 1), [(0, 1), (1, 1), (2, 1)])
        self.assertEqual(column.leash_trim(plan2, "s2", far, mem)[-1], (2 + column.LEASH_FAR, 1))

    def test_no_deadlock_with_two_scouts(self) -> None:
        # Оба разведчика за поводком, ведомые подойти не могут — оба отпускаются, каждый своим счётчиком
        mem = self._mem()
        plan = self._plan(mem, (column.LEASH + 2, 1), (column.LEASH + 3, 1), [(2, 1), (1, 1), (0, 1)])
        p1, p2 = [(column.LEASH + 3, 0)], [(column.LEASH_FAR + 3, 1)]
        plan.positions["s2"] = (column.LEASH_FAR + 2, 1)
        outs1, outs2 = [], []
        for _ in range(column.LEASH_STALL_TURNS + 2):
            outs1.append(column.leash_trim(plan, "s1", list(p1), mem))
            outs2.append(column.leash_trim(plan, "s2", list(p2), mem))
        self.assertEqual(outs1[0], [])
        self.assertEqual(outs2[0], [])
        self.assertEqual(outs1[-1], p1)
        self.assertEqual(outs2[-1], p2)

    def test_scouts_diverge_in_open_map(self) -> None:
        # Открытое поле: без расхождения второй разведчик шёл бы след в след за ведущим
        known = {(x, y) for x in range(0, 13) for y in range(0, 13)}
        mem = MapMemory()
        mem.round_id = "r-div"
        mem.verified_safe.update(known)
        mice = [mouse("s1", (10, 10), hp=70), mouse("s2", (9, 10), hp=80)]
        mice += [mouse(f"f{i}", (8 - i, 10)) for i in range(3)]
        for turn in range(1, 11):
            st = {"roundId": "r-div", "turnNo": turn, "mapSize": [911, 911],
                  "cells": [list(c) for c in known], "mice": mice}
            _, paths = plan_moves_with_paths(st, mem)
            self.assertEqual([m for m, r in mem.mouse_roles.items() if r == "SCOUT"], ["s1", "s2"])
            self.assertEqual(sorted(m for m, r in mem.mouse_roles.items() if r == "FOLLOWER"), ["f0", "f1", "f2"])
            new = []
            for m in mice:
                p = paths.get(m["id"])
                if p:
                    for c in p[1:]:
                        mem.verified_safe.add(tuple(c))
                        known.update((c[0] + dx, c[1] + dy) for dx in range(-2, 3) for dy in range(-2, 3))
                    m = dict(m, position=p[-1])
                new.append(m)
            mice = new
        pos = {m["id"]: tuple(m["position"]) for m in mice}
        self.assertGreater(column._manhattan(pos["s1"], pos["s2"]), column.DIVERGE_RADIUS)
        self.assertGreater(column._manhattan(pos["s1"], (10, 10)), 20)  # оба продвигаются
        self.assertGreater(column._manhattan(pos["s2"], (9, 10)), 20)
        for fid in ("f0", "f1", "f2"):  # ведомые не стоят
            self.assertGreater(column._manhattan(pos[fid], (5, 10)), 10)


class EvacuationTests(ColumnTestBase):
    """Живой test-17: эвакуант с полным карманом стоял на краю слоя ~100 ходов, разведчик кружил вокруг."""

    def _setup(self, hp, unverified=(), cap=0):
        mem = MapMemory()
        mem.round_id = "r-evac"
        mem.exit_pos = (0, 1)
        mem.exit_cells = {(0, 1)}
        layer = {(x, 1) for x in range(10, 31)}
        mem.verified_safe.update(layer)
        mem.cells.update(layer)
        mem.cells.update(unverified)
        mice = [mouse("s", (30, 1)), mouse("e", (10, 1), hp=hp, coins=5, cap=cap)]
        plan = column.plan_turn(mice, mem, 50, {"e"})
        return mem, plan, mice[1]

    def test_weak_evacuee_takes_capped_bridge_toward_exit(self) -> None:
        mem, plan, e = self._setup(25, unverified={(x, 1) for x in range(5, 10)})
        path = column.follower_path(plan, e, mem, set(), {}, set(), True)
        self.assertEqual(path, [(9, 1), (8, 1)][: column.BRIDGE_STEP_CAP])

    def test_strong_evacuee_bridges_at_full_pace(self) -> None:
        mem, plan, e = self._setup(100, unverified={(x, 1) for x in range(5, 10)})
        path = column.follower_path(plan, e, mem, set(), {}, set(), True)
        self.assertEqual(path, [(x, 1) for x in range(9, 4, -1)])
        # под шапкой слабый тоже переживёт люк
        mem, plan, e = self._setup(25, unverified={(x, 1) for x in range(5, 10)}, cap=1)
        self.assertEqual(len(column.follower_path(plan, e, mem, set(), {}, set(), True)), 5)

    def test_evacuee_without_known_way_follows_scout(self) -> None:
        mem, plan, e = self._setup(25)
        path = column.follower_path(plan, e, mem, set(), {}, set(), True)
        self.assertTrue(path, "must not freeze at the layer edge")
        self.assertGreater(path[-1][0], 10)

    def test_evacuee_not_scout_and_not_leash_anchor(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-evac"
        mem.exit_pos = (455, 455)
        mem.cells.update((x, y) for x in range(0, 61) for y in range(0, 3))
        mice = [mouse("rich", (40, 1), coins=5), mouse("s", (8, 1), hp=60), mouse("f", (0, 1), coins=2)]
        plan = column.plan_turn(mice, mem, 10, {"rich"})
        self.assertEqual(plan.scouts, ["s"])  # rich (полный HP, но эвакуируется) не разведчик
        path = [(x, 1) for x in range(9, 14)]
        # поводок — от f (0,1), а не от эвакуанта rich (40,1)
        self.assertEqual(column.leash_trim(plan, "s", list(path), mem)[-1], (column.LEASH, 1))
        # остались только эвакуанты — поводка нет
        plan = column.plan_turn(mice, mem, 11, {"rich", "f"})
        self.assertEqual(plan.scouts, ["s"])
        self.assertEqual(column.leash_trim(plan, "s", list(path), mem), path)

    def test_scout_with_full_pocket_steps_down(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-evac"
        mice = [mouse("a", (0, 0), hp=60), mouse("b", (1, 0), hp=70), mouse("c", (2, 0))]
        self.assertEqual(column.plan_turn(mice, mem, 1).scouts, ["a", "b"])
        mice[0] = mouse("a", (0, 0), hp=100, cheese=2, coins=5)
        plan = column.plan_turn(mice, mem, 2, {"a"})
        self.assertEqual(plan.scouts, ["b", "c"])
        self.assertIn("a", plan.followers)


class FollowerUnstuckTests(ColumnTestBase):
    """Слой не доходит до разведчика (живой test-16): мостик по непроверенным клеткам / телепорт."""

    def _setup(self, follower, layer, unverified=(), scout=(20, 1), turn=50):
        mem = MapMemory()
        mem.round_id = "r-unstuck"
        mem.verified_safe.update(layer)
        mem.cells.update(layer)
        mem.cells.update(unverified)
        # f0 с монетами — не разведчик (иначе при 2 мышах оба разведчики)
        mice = [mouse("s", scout, cap=1), mouse("f0", follower, coins=column.SCOUT_DROP_COINS)]
        plan = column.plan_turn(mice, mem, turn)
        return mem, plan, mice[1]

    def test_bridge_across_two_unverified_cells(self) -> None:
        layer = {(x, 1) for x in range(0, 6)} | {(x, 1) for x in range(8, 21)}
        mem, plan, f = self._setup((5, 1), layer, unverified={(6, 1), (7, 1)})
        self.assertEqual(column.follower_path(plan, f, mem, set(), {}, set(), False), [(6, 1), (7, 1)])
        # Без ограничения темпа мостик ведёт дальше по слою за разрывом
        with unittest.mock.patch.object(column, "BRIDGE_STEP_CAP", 3):
            path = column.follower_path(plan, f, mem, set(), {}, set(), False)
        self.assertEqual(path[:3], [(6, 1), (7, 1), (8, 1)])
        self.assertGreater(path[-1][0], 8)
        # Туман вместо непроверенных клеток — мостика нет, стоим
        mem2, plan2, f2 = self._setup((5, 1), layer)
        self.assertEqual(column.follower_path(plan2, f2, mem2, set(), {}, set(), False), [])

    def test_bridge_step_cap(self) -> None:
        layer = {(x, 1) for x in range(0, 6)} | {(x, 1) for x in range(10, 21)}
        mem, plan, f = self._setup((3, 1), layer, unverified={(x, 1) for x in range(6, 10)})
        path = column.follower_path(plan, f, mem, set(), {}, set(), False)
        # слой до разрыва — обычным ходом, дальше не больше BRIDGE_STEP_CAP непроверенных клеток
        self.assertEqual(path, [(4, 1), (5, 1)] + [(x, 1) for x in range(6, 6 + column.BRIDGE_STEP_CAP)])

    def test_no_change_when_layer_path_exists(self) -> None:
        layer = {(x, 1) for x in range(0, 21)}
        shortcut = {(x, 0) for x in range(0, 21)}
        mem, plan, f = self._setup((0, 1), layer, unverified=shortcut)
        path = column.follower_path(plan, f, mem, set(), {}, set(), False)
        mem2, plan2, f2 = self._setup((0, 1), layer)
        self.assertEqual(path, column.follower_path(plan2, f2, mem2, set(), {}, set(), False))
        self.assertTrue(all(c in layer for c in path))

    def test_teleport_fallback(self) -> None:
        layer = {(x, 1) for x in range(0, 6)} | {(x, 1) for x in range(15, 21)}
        tp = (6, 1)
        for turn, expect_tp in ((20, True), (12, False)):
            mem, plan, f = self._setup((3, 1), layer, unverified={tp}, turn=turn)
            mem.known_traps[tp] = 10
            mem.known_teleports[tp] = 10
            mem.teleport_outcomes[tp] = [(18, 1)]
            active = {tp} if expect_tp else set()  # как в планировщике: активный телепорт в hard_avoid
            path = column.follower_path(plan, f, mem, active, {}, set(), False)
            if expect_tp:
                self.assertEqual(path, [(4, 1), (5, 1), tp])
            else:
                self.assertEqual(path, [(4, 1), (5, 1)])  # неактивный — к краю слоя, не на ловушку
        # Исходы дальше от разведчика, чем сама мышь — не прыгаем
        mem, plan, f = self._setup((3, 1), layer, unverified={tp}, turn=20)
        mem.known_traps[tp] = mem.known_teleports[tp] = 10
        mem.teleport_outcomes[tp] = [(0, 30)]
        self.assertNotIn(tp, column.follower_path(plan, f, mem, {tp}, {}, set(), False))


class SoloTests(ColumnTestBase):
    """Живые test-18 (760-830) и test-19 (490-820): ведомые стояли далеко от разведчика / у тумана."""

    def _mem(self) -> MapMemory:
        mem = MapMemory()
        mem.round_id = "r-solo"
        mem.exit_pos = (455, 455)
        mem.cells.update((x, y) for x in range(0, 121) for y in range(0, 3))
        return mem

    def test_far_follower_is_solo_not_leash_anchor(self) -> None:
        mem = self._mem()
        mice = [mouse("s", (100, 1), hp=60), mouse("f", (0, 1), coins=2), mouse("g", (95, 1), coins=2)]
        plan = column.plan_turn(mice, mem, 1)
        self.assertEqual(plan.scouts, ["s"])
        self.assertEqual(plan.solo, {"f"})  # 100 шагов по известным клеткам > FAR_FOLLOWER_DIST
        self.assertEqual(plan.followers, {"g"})
        self.assertEqual(column.role_of(plan, "f"), column.SOLO)
        # поводок — только от g
        self.assertEqual(column.leash_trim(plan, "s", [(101, 1)], mem), [(101, 1)])
        # вернулся к разведчику (<= LEASH) — снова ведомый
        mice[1] = mouse("f", (92, 1), coins=2)
        self.assertNotIn("f", column.plan_turn(mice, mem, 2).solo)

    def test_stalled_follower_and_evacuee_become_solo(self) -> None:
        mem = self._mem()
        mice = [mouse("s", (40, 1), hp=60), mouse("f", (15, 1), coins=2), mouse("e", (39, 0), coins=5)]
        solo_at = {}
        for t in range(1, 8):
            plan = column.plan_turn(mice, mem, t, {"e"})
            for mid in plan.solo:
                solo_at.setdefault(mid, t)
        # f стоит в 25 > 2*LEASH клетках: SOLO после FOLLOWER_IDLE_TURNS ходов на месте;
        # эвакуант e рядом с разведчиком, но стоит — SOLO после EVAC_IDLE_TURNS и не возвращается
        self.assertEqual(solo_at["f"], 1 + column.FOLLOWER_IDLE_TURNS)
        self.assertEqual(solo_at["e"], 1 + column.EVAC_IDLE_TURNS)
        self.assertIn("e", plan.solo)

    def test_close_waiting_follower_stays_in_column(self) -> None:
        mem = self._mem()
        mice = [mouse("s", (12, 1), hp=60), mouse("f", (0, 1), coins=2)]
        for t in range(1, 10):
            plan = column.plan_turn(mice, mem, t)
        self.assertEqual(plan.followers, {"f"})

    def test_fallback_scout_sticky_and_never_evacuee(self) -> None:
        # живой test-18 (770-830): все hp 50 без сыра — запасной разведчик скакал между 112f и 6b6a
        mem = self._mem()
        mice = [mouse("a", (10, 1), hp=50), mouse("b", (11, 1), hp=50), mouse("c", (12, 1), hp=50)]
        first = column.plan_turn(mice, mem, 1).scouts
        self.assertEqual(len(first), 1)
        for t in range(2, 12):
            moved = [mouse(m["id"], ((t * 7 + i * 13) % 100, 1), hp=50) for i, m in enumerate(mice)]
            self.assertEqual(column.plan_turn(moved, mem, t).scouts, first)
        # живой test-19: эвакуант с полным карманом запасным не становится; все эвакуируются — разведчика нет
        mem = self._mem()
        mice = [mouse("a", (10, 1), coins=5), mouse("b", (11, 1), coins=5)]
        plan = column.plan_turn(mice, mem, 1, {"a", "b"})
        self.assertEqual(plan.scouts, [])
        self.assertEqual(plan.solo, {"a", "b"})

    def test_retreat_scout_and_solo_may_enter_fog(self) -> None:
        from planner import PathCosts
        mem = self._mem()
        mice = [mouse("a", (10, 1), hp=50), mouse("b", (100, 1), hp=50, coins=2), mouse("c", (11, 1), hp=50, coins=2)]
        plan = column.plan_turn(mice, mem, 1)
        self.assertEqual(plan.scouts, ["a"])
        self.assertEqual(plan.solo, {"b"})
        for mid, forbid in (("a", False), ("b", False), ("c", True)):
            costs = PathCosts(forbid_fog=True)
            column.adjust_costs(plan, next(m for m in mice if m["id"] == mid), costs, mem)
            self.assertEqual(costs.forbid_fog, forbid, mid)

    def test_planner_far_follower_moves(self) -> None:
        # ведомый в 100 клетках от разведчика, слоя к нему нет: раньше стоял (follower_path -> []), теперь SOLO и идёт
        bot_config.configure("all=1,field=0")  # SOLO колонны; с полем роли раздаёт fieldnav
        mem = MapMemory()
        mice = [mouse("s", (100, 1), hp=60), mouse("f", (0, 1), coins=2), mouse("g", (99, 1), coins=2)]
        st = {"roundId": "r-solo-p", "turnNo": 50, "size": [911, 911],
              "cells": [[x, y] for x in range(0, 121) for y in range(0, 3)], "mice": mice}
        _, paths = plan_moves_with_paths(st, mem)
        self.assertEqual(mem.mouse_roles["f"], column.SOLO)
        self.assertTrue(paths.get("f") and len(paths["f"]) > 1, "far follower must not stand")


if __name__ == "__main__":
    unittest.main()
