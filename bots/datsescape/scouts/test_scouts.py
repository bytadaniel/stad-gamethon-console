from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent.parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from planner import MapMemory  # noqa: E402
from scouts import ScoutsConfig, ScoutsStrategy  # noqa: E402
from scouts.roles import (  # noqa: E402
    CARRIER,
    PROBE,
    RETREAT,
    RUSH_FOLLOWER,
    RUSH_LEADER,
    RUSH_SOLO,
    SPAWN_LOOT,
    MouseInfo,
    assign_roles,
)

SIZE = 41  # центр (20, 20)


def mouse(mid, pos, hp=100, coins=0, cheese=0, cap=0, speed=5, facing="right"):
    return {
        "id": mid,
        "position": list(pos),
        "facing": facing,
        "hp": hp,
        "speed": speed,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": {"boots": 0, "belt": 0, "armor": 0, "cap": cap},
    }


def corridor_state(turn, mice, coins=(), extra=None):
    """Горизонтальный коридор y=20 от x=2 до центра (20,20), остальное — стены вокруг."""
    cells = [[x, 20] for x in range(2, 21)]
    walls = [[x, 19] for x in range(2, 21)] + [[x, 21] for x in range(2, 21)] + [[1, 20]]
    st = {
        "roundId": "r1",
        "turnNo": turn,
        "size": [SIZE, SIZE],
        "cells": cells,
        "walls": walls,
        "coins": [list(c) for c in coins],
        "mice": mice,
    }
    st.update(extra or {})
    return st


def cfg(**kw):
    # rush=0: старые тесты проверяют фазу ролей (фаза 2) как есть; рывок — в RushTests.
    c = ScoutsConfig(persist=0, spawn_loot_turns=0, spawn_safe_radius=1, rush=0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class RolesTests(unittest.TestCase):
    def info(self, mid, hp=100, coins=0, cap=False):
        return MouseInfo(mid, hp, coins, 0, cap)

    def test_spawn_phase(self):
        r = assign_roles([self.info("a")], ScoutsConfig(), expedition_turn=0, losses=0)
        self.assertEqual(r, {"a": SPAWN_LOOT})

    def test_damaged(self):
        r = assign_roles([self.info("a", hp=50), self.info("b", hp=40, coins=2)], cfg(probes_target=0), 20, 0)
        self.assertEqual(r, {"a": PROBE, "b": RETREAT})

    def test_probe_choice_order(self):
        mice = [self.info("rich", coins=3), self.info("poor", coins=1), self.info("cap", coins=4, cap=True)]
        r = assign_roles(mice, cfg(probes_target=2), 20, 0)
        self.assertEqual(r["cap"], PROBE)
        self.assertEqual(r["poor"], PROBE)
        self.assertEqual(r["rich"], CARRIER)

    def test_loss_budget(self):
        mice = [self.info("a"), self.info("b", hp=30)]
        r = assign_roles(mice, cfg(probes_target=2, loss_budget=2), 20, losses=2)
        self.assertEqual(r, {"a": CARRIER, "b": PROBE})

    def test_sticky_probe(self):
        mice = [self.info("a"), self.info("b")]
        r = assign_roles(mice, cfg(probes_target=1), 20, 0, prev_roles={"b": PROBE})
        self.assertEqual(r["b"], PROBE)


class StrategyTests(unittest.TestCase):
    def test_probe_never_ends_on_coins(self):
        s = ScoutsStrategy(cfg(probes_target=1))
        mem = MapMemory()
        st = corridor_state(5, [mouse("p", (2, 20))], coins=[(7, 20)])
        payload, _ = s.plan(st, mem)
        cmd = payload["mice"][0]
        self.assertEqual(s.roles["p"], PROBE)
        self.assertIn("path", cmd)
        self.assertNotEqual(cmd["path"][-1], [7, 20])
        self.assertLessEqual(len(cmd["path"]), 5)

    def test_carrier_stays_on_safe_layer(self):
        s = ScoutsStrategy(cfg(probes_target=0))
        mem = MapMemory()
        s.k.safe.update({(x, 20) for x in range(2, 5)})
        st = corridor_state(5, [mouse("c", (2, 20))])
        payload, _ = s.plan(st, mem)
        cmd = payload["mice"][0]
        self.assertEqual(s.roles["c"], CARRIER)
        for c in cmd.get("path", []):
            self.assertTrue(s.k.is_safe(tuple(c)), c)
        self.assertEqual(cmd["path"][-1], [4, 20])

    def test_retreat_breaks_out_after_standing_still(self):
        # Живой dats-escape-test-13: раненая мышь с монетами, безопасный слой из 1 клетки
        # (после рестарта бота) — крутилась на месте 35+ ходов.
        s = ScoutsStrategy(cfg(probes_target=0))
        mem = MapMemory()
        moved_at = None
        for turn in range(5, 5 + s.RETREAT_STUCK_RELEASE + 3):
            st = corridor_state(turn, [mouse("r", (2, 20), hp=40, coins=3)])
            payload, _ = s.plan(st, mem)
            self.assertEqual(s.roles["r"], RETREAT)
            if payload["mice"] and payload["mice"][0].get("path"):
                moved_at = turn
                break
        self.assertIsNotNone(moved_at)
        self.assertGreaterEqual(moved_at - 5, s.RETREAT_STUCK_RELEASE)

    def test_carrier_evacuates_on_safe_route(self):
        s = ScoutsStrategy(cfg(probes_target=0, evac_coins=2))
        mem = MapMemory()
        s.k.safe.update({(x, 20) for x in range(14, 20)})
        st = corridor_state(5, [mouse("c", (16, 20), coins=2)])
        payload, _ = s.plan(st, mem)
        self.assertEqual(payload["mice"][0]["path"][-1], [20, 20])

    def test_hatch_detected_from_moves(self):
        s = ScoutsStrategy(cfg(probes_target=1))
        mem = MapMemory()
        s.plan(corridor_state(5, [mouse("p", (2, 20))]), mem)
        sent = s.k.sent_paths["p"]
        self.assertEqual(sent[:3], [(3, 20), (4, 20), (5, 20)])
        mv = {"mouseId": "p", "action": "move", "requested": len(sent), "steps": 3,
              "completed": False, "reason": "trap", "alive": True, "position": [5, 20]}
        s.plan(corridor_state(6, [mouse("p", (5, 20), hp=50)], extra={"moves": [mv]}), mem)
        self.assertIn((5, 20), s.k.hatches)
        self.assertIn((4, 20), s.k.safe)
        self.assertFalse(s.k.is_safe((5, 20)))
        self.assertEqual(s.roles["p"], PROBE)  # побитый и пустой — остаётся зондом
        for c in s.k.sent_paths.get("p", []):
            self.assertNotEqual(c, (5, 20))

    def test_ball_sweep_blocks_path(self):
        s = ScoutsStrategy(cfg(probes_target=1))
        mem = MapMemory()
        ball = {"position": [10, 20], "type": "ball", "facing": "left", "active": True}
        payload, _ = s.plan(corridor_state(5, [mouse("p", (2, 20))], extra={"traps": [ball]}), mem)
        sweep = set().union(*(sw for sw, _ in s.k.ball_sweeps()))
        self.assertIn((4, 20), sweep)  # 6 клеток влево от (10,20)
        cmd = payload["mice"][0]
        for c in cmd.get("path", []):
            self.assertNotIn(tuple(c), sweep)

    def test_loss_and_new_expedition(self):
        s = ScoutsStrategy(cfg(probes_target=1))
        mem = MapMemory()
        s.plan(corridor_state(5, [mouse("a", (2, 20)), mouse("b", (3, 20))]), mem)
        s.plan(corridor_state(6, [mouse("b", (3, 20))]), mem)
        self.assertEqual(s.k.exp_losses, 1)
        s.plan(corridor_state(7, []), mem)
        s.plan(corridor_state(12, [mouse("a", (2, 20)), mouse("b", (3, 20))]), mem)
        self.assertEqual(s.k.expedition, 2)
        self.assertEqual(s.k.exp_losses, 0)

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "k.json"
            s = ScoutsStrategy(cfg(persist=1), path)
            s.k.hatches.add((5, 20))
            s.k.safe.add((3, 20))
            s.k.save(force=True)
            s2 = ScoutsStrategy(cfg(persist=1), path)
            self.assertIn((5, 20), s2.k.hatches)
            self.assertIn((3, 20), s2.k.safe)

    def test_dead_end_filled_and_frontier(self):
        """Тупиковый отросток заливается, конец коридора у тумана — граница."""
        s = ScoutsStrategy(cfg(probes_target=1))
        # Коридор y=20 x=2..10, тупиковый отросток вниз (5,21)-(5,23) в стенах, дальше x>10 туман.
        cells = [[x, 20] for x in range(2, 11)] + [[5, y] for y in range(21, 24)]
        walls = [[x, 19] for x in range(1, 11)] + [[x, 21] for x in range(1, 11) if x != 5] + [[1, 20]]
        walls += [[4, y] for y in range(21, 25)] + [[6, y] for y in range(21, 25)] + [[5, 24]]
        st = {"roundId": "r1", "turnNo": 5, "size": [SIZE, SIZE], "cells": cells, "walls": walls,
              "mice": [mouse("p", (2, 20))]}
        s.plan(st, MapMemory())
        self.assertTrue({(5, 21), (5, 22), (5, 23)} <= s.k.dead)
        self.assertNotIn((9, 20), s.k.dead)
        self.assertIn((10, 20), s.k.frontier)
        self.assertNotIn((5, 23), s.k.frontier)

    def test_explore_targets_frontier_toward_center(self):
        s = ScoutsStrategy(cfg(probes_target=1, explore_mode=2))
        cells = [[x, 20] for x in range(2, 11)]
        walls = [[x, 19] for x in range(1, 11)] + [[x, 21] for x in range(1, 11)] + [[1, 20]]
        st = {"roundId": "r1", "turnNo": 5, "size": [SIZE, SIZE], "cells": cells, "walls": walls,
              "mice": [mouse("p", (2, 20))]}
        payload, _ = s.plan(st, MapMemory())
        self.assertEqual(s.explore["p"][0], (10, 20))
        self.assertEqual(payload["mice"][0]["path"][-1], [7, 20])

    def test_two_swarms_and_collector(self):
        s = ScoutsStrategy(cfg())
        mice = [mouse(f"m{i}", (2 + i, 20)) for i in range(5)]
        s.plan(corridor_state(5, mice), MapMemory())
        roles = list(s.roles.values())
        self.assertEqual(roles.count(PROBE), 4)
        self.assertEqual(roles.count(CARRIER), 1)
        self.assertEqual(sorted(s.swarm.values()), [0, 0, 1, 1])
        self.assertEqual(len(s.runners), 2)
        # Фланги противоположные: клетка выше оси — «чужая» ровно для одного роя.
        a, b = [mid for mid in s.runners]
        probe_cell = (10, 5)
        self.assertNotEqual(s._wrong_side(a)(probe_cell) > 0, s._wrong_side(b)(probe_cell) > 0)

    def test_dash_kills_weak_enemy(self):
        s = ScoutsStrategy(cfg(probes_target=1))
        enemy = {"id": "e1", "position": [8, 20], "facing": "right", "hp": 50, "speed": 5,
                 "dashCooldown": 3, "immunityTurns": 0, "equipment": {}, "pocket": {"coins": 1}}
        payload, _ = s.plan(corridor_state(5, [mouse("p", (3, 20), facing="right")], extra={"enemy": [enemy]}), MapMemory())
        cmd = payload["mice"][0]
        self.assertEqual(cmd.get("target"), "e1")
        self.assertEqual(cmd["path"][-1], [8, 20])

    def test_avoid_ending_in_enemy_dash_zone(self):
        s = ScoutsStrategy(cfg(probes_target=1, dash_attack=0))
        enemy = {"id": "e1", "position": [17, 20], "facing": "left", "hp": 100, "speed": 5,
                 "dashCooldown": 0, "immunityTurns": 0, "equipment": {}, "pocket": {}}
        payload, _ = s.plan(corridor_state(5, [mouse("p", (2, 20))], extra={"enemy": [enemy]}), MapMemory())
        self.assertIn((8, 20), s.enemy_threat)
        end = tuple(payload["mice"][0].get("path", [[2, 20]])[-1])
        self.assertNotIn(end, s.enemy_threat)

    def test_spawn_phase_no_loot_does_not_stand(self):
        s = ScoutsStrategy(cfg(spawn_loot_turns=8, probes_target=1))
        payload, _ = s.plan(corridor_state(1, [mouse("p", (2, 20))]), MapMemory())
        self.assertEqual(s.roles["p"], SPAWN_LOOT)
        self.assertIn("path", payload["mice"][0])

    def test_log_fields_prefixed(self):
        s = ScoutsStrategy(cfg())
        s.plan(corridor_state(5, [mouse("a", (2, 20))]), MapMemory())
        self.assertTrue(all(k.startswith("scouts_") for k in s.log_fields()))


def rcfg(**kw):
    return cfg(rush=1, **kw)


def gap_state(turn, mice, known_to=12):
    """Коридор y=20 известен только до x=known_to, дальше до центра туман: маршрута нет."""
    cells = [[x, 20] for x in range(2, known_to + 1)]
    walls = [[x, 19] for x in range(2, known_to + 1)] + [[x, 21] for x in range(2, known_to + 1)] + [[1, 20]]
    return {"roundId": "r1", "turnNo": turn, "size": [SIZE, SIZE], "cells": cells, "walls": walls, "mice": mice}


def open_state(turn, mice):
    """Открытое поле 7x7 у спавна (3..9, 3..9), остальное туман."""
    cells = [[x, y] for x in range(3, 10) for y in range(3, 10)]
    return {"roundId": "r1", "turnNo": turn, "size": [SIZE, SIZE], "cells": cells, "walls": [], "mice": mice}


class RushTests(unittest.TestCase):
    def test_groups_2_2_1_and_leaders_head_to_center(self):
        s = ScoutsStrategy(rcfg(spawn_loot_turns=8))
        mice = [mouse(f"m{i}", (4 + i, 5 + (i % 2))) for i in range(5)]
        payload, _ = s.plan(open_state(1, mice), MapMemory())
        f = s.log_fields()
        self.assertEqual(f["scouts_phase"], "RUSH")
        roles = sorted(s.roles.values())
        self.assertEqual(roles, sorted([RUSH_LEADER, RUSH_LEADER, RUSH_FOLLOWER, RUSH_FOLLOWER, RUSH_SOLO]))
        self.assertEqual(sorted(len(ms) for ms in s.groups.values()), [1, 2, 2])
        self.assertEqual(f["scouts_groups"]["m0"], [0, "leader"])
        self.assertEqual(f["scouts_groups"]["m1"], [0, "follower"])
        self.assertEqual(f["scouts_groups"]["m4"], [2, "solo"])
        cmds = {c["id"]: c for c in payload["mice"]}
        for mid in ("m0", "m2", "m4"):
            start = s.positions[mid]
            end = tuple(cmds[mid]["path"][-1])
            self.assertLess(s.k.dist_to_center(end), s.k.dist_to_center(start), mid)
        ends = [tuple(c["path"][-1]) for c in cmds.values() if "path" in c]
        self.assertEqual(len(ends), len(set(ends)))
        # Пары на разных флангах: клетка в стороне от оси «чужая» ровно для одной пары.
        cell = (30, 5)
        self.assertNotEqual(s._wrong_side("m0")(cell) > 0, s._wrong_side("m2")(cell) > 0)
        self.assertEqual(s._wrong_side("m4")(cell), 0.0)

    def test_fewer_mice_fill_pairs_first(self):
        for n, sizes in ((4, [2, 2]), (3, [1, 2]), (2, [2]), (1, [1])):
            s = ScoutsStrategy(rcfg())
            mice = [mouse(f"m{i}", (4 + i, 5)) for i in range(n)]
            s.plan(open_state(1, mice), MapMemory())
            self.assertEqual(sorted(len(ms) for ms in s.groups.values()), sizes, n)

    def test_follower_stays_behind_leader_on_walked_cells(self):
        s = ScoutsStrategy(rcfg())
        s.k.safe.update({(x, 20) for x in range(2, 9)})
        payload, _ = s.plan(gap_state(5, [mouse("a", (8, 20)), mouse("b", (2, 20))]), MapMemory())
        self.assertEqual(s.roles, {"a": RUSH_LEADER, "b": RUSH_FOLLOWER})
        cmds = {c["id"]: c for c in payload["mice"]}
        fpath = [tuple(c) for c in cmds["b"]["path"]]
        self.assertEqual(fpath[-1], (6, 20))  # 2 клетки позади ведущего
        for c in fpath:
            self.assertIn(c, s.k.safe)
        self.assertGreater(cmds["a"]["path"][-1][0], 8)  # ведущий — вперёд, в туман

    def test_route_detection(self):
        s = ScoutsStrategy(rcfg(probes_target=1))
        s.plan(corridor_state(5, [mouse("p", (2, 20))]), MapMemory())
        self.assertEqual(s.phase, "ROLES")
        self.assertEqual(s.roles["p"], PROBE)
        s2 = ScoutsStrategy(rcfg(probes_target=1))
        s2.plan(gap_state(5, [mouse("p", (2, 20))]), MapMemory())
        self.assertEqual(s2.phase, "RUSH")
        self.assertEqual(s2.roles["p"], RUSH_SOLO)

    def test_route_found_switches_to_roles(self):
        """Туман в коридоре открылся — со следующей проверки фаза ROLES."""
        s = ScoutsStrategy(rcfg(probes_target=1, route_check_every=1))
        mem = MapMemory()
        s.plan(gap_state(5, [mouse("p", (2, 20))]), mem)
        self.assertEqual(s.phase, "RUSH")
        s.plan(corridor_state(6, [mouse("p", (2, 20))]), mem)
        self.assertEqual(s.phase, "ROLES")

    def test_leader_death_promotes_follower(self):
        s = ScoutsStrategy(rcfg())
        mem = MapMemory()
        s.k.safe.update({(x, 20) for x in range(2, 9)})
        s.plan(gap_state(5, [mouse("a", (8, 20)), mouse("b", (4, 20))]), mem)
        self.assertEqual(s.roles["b"], RUSH_FOLLOWER)
        payload, _ = s.plan(gap_state(6, [mouse("b", (6, 20))]), mem)
        self.assertEqual(s.roles, {"b": RUSH_SOLO})
        self.assertEqual(s.log_fields()["scouts_groups"]["b"], [0, "solo"])
        self.assertGreater(payload["mice"][0]["path"][-1][0], 6)

    def test_no_spawn_loot_in_rush(self):
        s = ScoutsStrategy(rcfg(spawn_loot_turns=8))
        mem = MapMemory()
        payload, _ = s.plan(gap_state(1, [mouse("a", (2, 20)), mouse("b", (3, 20))]), mem)
        self.assertNotIn(SPAWN_LOOT, s.roles.values())
        moving = [c for c in payload["mice"] if c.get("path")]
        self.assertTrue(moving)

    # --- живой test-18: ведомые у спавна упёрлись друг в друга и сгорели в зоне спавна ---
    @staticmethod
    def _apply(payload, positions):
        """Последовательное выполнение команд, как на сервере: шаг в занятую клетку — столкновение."""
        pos = dict(positions)
        hits = []
        for c in payload["mice"]:
            for q in map(tuple, c.get("path") or ()):
                if q in {p for i, p in pos.items() if i != c["id"]}:
                    hits.append((c["id"], q))
                    break
                pos[c["id"]] = q
        return pos, hits

    def test_adjacent_followers_do_not_deadlock(self):
        s = ScoutsStrategy(rcfg())
        s.k.safe.update({(x, 20) for x in range(2, 15)})
        mice = [mouse("a", (12, 20)), mouse("b", (3, 20)), mouse("c", (13, 20)), mouse("d", (4, 20))]
        st = gap_state(9, mice, known_to=14)
        payload, _ = s.plan(st, MapMemory())
        self.assertEqual(s.roles["b"], RUSH_FOLLOWER)
        self.assertEqual(s.roles["d"], RUSH_FOLLOWER)
        cmds = {c["id"]: c for c in payload["mice"]}
        self.assertTrue(cmds["b"].get("path") and cmds["d"].get("path"), cmds)
        start = {m["id"]: tuple(m["position"]) for m in mice}
        end, hits = self._apply(payload, start)
        self.assertEqual(hits, [])
        self.assertNotEqual(end["b"], start["b"])
        self.assertNotEqual(end["d"], start["d"])

    def test_followers_leave_spawn_even_if_leaders_gone(self):
        s = ScoutsStrategy(rcfg())
        mem = MapMemory()
        spawn = [(4, 5), (5, 5), (4, 6), (5, 6)]
        mice = [mouse(i, p) for i, p in zip("abcd", spawn)]
        s.plan(open_state(1, mice), mem)
        self.assertIsNotNone(s.k.exp_spawn)
        # Ход 9: ведущие (a, c) ушли далеко, ведомые (b, d) стоят рядом у спавна.
        mice = [mouse("a", (9, 9)), mouse("b", (4, 6)), mouse("c", (9, 3)), mouse("d", (4, 5))]
        payload, _ = s.plan(open_state(9, mice), mem)
        cmds = {c["id"]: c for c in payload["mice"]}
        start = {m["id"]: tuple(m["position"]) for m in mice}
        end, hits = self._apply(payload, start)
        self.assertEqual(hits, [])
        for mid in ("b", "d"):
            self.assertTrue(cmds[mid].get("path"), cmds[mid])
            self.assertLess(s.k.dist_to_center(end[mid]), s.k.dist_to_center(start[mid]), mid)

    def test_spawn_zone_beats_enemy_threat(self):
        """Живой test-18: враг у спавна «запирал» ведомых в кармане, пока сток HP их не убил.
        Коридор y=5 — единственный выход из спавна, и он ведёт к врагу."""
        def st(turn, mice, enemy=None):
            cells = [[x, 5] for x in range(2, 17)]
            walls = [[x, 4] for x in range(1, 17)] + [[x, 6] for x in range(1, 17)] + [[1, 5]]
            out = {"roundId": "r1", "turnNo": turn, "size": [SIZE, SIZE], "cells": cells, "walls": walls, "mice": mice}
            if enemy:
                out["enemy"] = [enemy]
            return out

        s = ScoutsStrategy(rcfg())
        mem = MapMemory()
        s.plan(st(1, [mouse(i, (x, 5)) for i, x in zip("abcd", (2, 3, 4, 5))]), mem)
        self.assertEqual(s.k.exp_spawn, (3, 5))
        enemy = {"id": "e1", "position": [11, 5], "facing": "left", "hp": 100, "speed": 5,
                 "dashCooldown": 0, "immunityTurns": 0, "pocket": {"coins": 0}, "equipment": {}}
        mice = [mouse("a", (16, 5)), mouse("b", (3, 5)), mouse("c", (15, 5)), mouse("d", (2, 5))]
        payload, _ = s.plan(st(9, mice, enemy), mem)
        self.assertIn((3, 5), s.enemy_threat)
        cmds = {c["id"]: c for c in payload["mice"]}
        start = {m["id"]: tuple(m["position"]) for m in mice}
        end, hits = self._apply(payload, start)
        self.assertEqual(hits, [])
        for mid in ("b", "d"):
            self.assertTrue(cmds[mid].get("path"), cmds[mid])
            self.assertGreater(end[mid][0], start[mid][0], mid)

    def test_spawn_bounce_marks_halo(self):
        s = ScoutsStrategy(rcfg())
        mem = MapMemory()
        s.plan(open_state(5, [mouse("a", (5, 5))]), mem)
        s.k.sent_paths["a"] = [(6, 5), (7, 5)]
        st = open_state(6, [mouse("a", (5, 5))])
        st["moves"] = [{"mouseId": "a", "action": "move", "steps": 0, "reason": "spawn", "position": [5, 5]}]
        s.plan(st, mem)
        self.assertIn((6, 5), s.k.spawn_blocks)
        self.assertIn((7, 6), s.k.spawn_halo)
        cost = s._rush_cost("a")
        self.assertIsNone(cost((6, 5)))
        self.assertGreater(cost((7, 6)), cost((3, 9)))


if __name__ == "__main__":
    unittest.main()
