"""F: поле расстояний (field), двери и пути (fieldnav), замкнутые прогоны на синтетике (sim_maze)."""
from __future__ import annotations

import heapq
import random
import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as bot_config  # noqa: E402
import field  # noqa: E402
import fieldnav  # noqa: E402
import sim_maze  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402

INF = field.INF


def mouse(mid, pos, hp=100, coins=0, cheese=0):
    return {"id": mid, "position": list(pos), "facing": "right", "speed": 5, "hp": hp,
            "pocket": {"coins": coins, "cheese": cheese}, "equipment": {}}


def memory(art, exit_pos=(40, 40), safe=()):
    """Карта из строк: '#' стена, '.' пол, ' ' неизвестно; левый верхний угол (10, 10)."""
    mem = MapMemory()
    mem.round_id = "r-f"
    mem.exit_pos = exit_pos
    mem.exit_cells = {(exit_pos[0] + dx, exit_pos[1] + dy) for dx in range(-2, 3) for dy in range(-2, 3)}
    for y, row in enumerate(art):
        for x, ch in enumerate(row):
            if ch == "#":
                mem.walls.add((10 + x, 10 + y))
            elif ch != " ":
                mem.cells.add((10 + x, 10 + y))
    mem.verified_safe = set(safe)
    return mem


def upd(mem, turn=1, mice=(), traps=None, budget=10 ** 7, size=(81, 81)):
    return field.on_update({"size": size, "mice": list(mice)}, mem, turn, traps, budget)


def reference(fld):
    """Полная Дейкстра по домену с теми же граничными значениями."""
    W, d = fld.W, list(fld.g)
    for i in range(len(d)):
        if fld.dom[i] and i not in fld.exit_idx:
            d[i] = INF
    heap = [(v, i) for i, v in enumerate(d) if v < INF and fld.w[i] < INF]
    heapq.heapify(heap)
    while heap:
        v, i = heapq.heappop(heap)
        if v > d[i]:
            continue
        for n in (i + 1, i - 1, i + W, i - W):
            if 0 <= n < len(d) and fld.dom[n] and n not in fld.exit_idx and fld.w[n] < INF and v + fld.w[i] < d[n]:
                d[n] = v + fld.w[i]
                heapq.heappush(heap, (d[n], n))
    return {i: d[i] for i in range(len(d)) if fld.dom[i] and fld.w[i] < INF}


class FlagCase(unittest.TestCase):
    def setUp(self):
        self._saved = bot_config.flags_dict()
        bot_config.configure("all=1")

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(bot_config.FLAGS, k, v)


class FieldTests(FlagCase):
    def _grow(self, mem, rnd, n):
        for _ in range(n):
            c = (rnd.randrange(81), rnd.randrange(81))
            if c in mem.exit_cells or c in mem.walls:
                continue
            if rnd.random() < 0.4:
                mem.walls.add(c)
                mem.cells.discard(c)
                mem.verified_safe.discard(c)
            else:
                mem.cells.add(c)
                if rnd.random() < 0.5:
                    mem.verified_safe.add(c)

    def test_incremental_equals_full_recompute(self):
        for seed in range(3):
            rnd, mem = random.Random(seed), memory([])
            for step in range(6):
                self._grow(mem, rnd, 150)
                traps = (set(rnd.sample(sorted(mem.cells), 3)), set(), set(rnd.sample(sorted(mem.cells), 3)))
                fld = upd(mem, step, traps=traps)
                self.assertEqual(fld.heap, [])
                ref = reference(fld)
                self.assertEqual({i: fld.g[i] for i in ref}, ref, (seed, step))

    def test_budget_carries_over_to_the_same_result(self):
        rnd, mem = random.Random(7), memory([])
        backlog = 0
        for step in range(20):
            self._grow(mem, rnd, 100)
            fld = upd(mem, step, budget=30)
            self.assertLessEqual(fld.pops_last, 60)
            backlog = max(backlog, len(fld.heap))
        self.assertGreater(backlog, 0)
        while fld.heap:
            fld.process(500)
        ref = reference(fld)
        self.assertEqual({i: fld.g[i] for i in ref}, ref)

    def test_monotone_every_cell_has_a_lower_neighbour(self):
        rnd, mem = random.Random(3), memory([])
        self._grow(mem, rnd, 1200)
        fld = upd(mem)
        for c in mem.cells - mem.exit_cells:
            if fld.val(c) < INF:
                x, y = c
                low = min(fld.val(n) + fld.cost(n) for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
                self.assertEqual(fld.val(c), low)

    def test_partial_evacuation_cells_do_not_recreate_field(self):
        mem = memory(["...."])
        fld = upd(mem)
        mem.exit_cells, mem.exit_pos = {(41, 40), (42, 40)}, (41, 40)  # сервер показал часть площадки
        self.assertIs(upd(mem, 2), fld)
        self.assertEqual(len(fld.exit_cells), 25)

    def test_dead_end_filled_but_not_loot_mouse_or_fog(self):
        art = ["##########",
               "#.......  ",
               "####.#####",
               "   #.#    ",
               "   #.#    ",
               "   ###    "]
        branch = {(14, y) for y in (12, 13, 14)}
        fld = upd(memory(art))
        self.assertTrue(branch <= fld.dead)
        self.assertEqual(fld.val((14, 14)), INF)
        self.assertNotIn((17, 11), fld.dead)  # фронтир
        mem = memory(art)
        mem.coins[(14, 14)] = 1
        fld = upd(mem)
        self.assertFalse(branch & fld.dead)
        mem.coins.clear()  # монету забрали — ветка заливается
        self.assertTrue(branch <= upd(mem, 2).dead)
        # мышь попала в залитую ветку (телепорт): дорога наружу снова открыта
        fld = upd(mem, 3, [mouse("m", (14, 13))])
        self.assertLess(fld.val((14, 13)), INF)
        self.assertIn((14, 14), fld.dead)

    def test_closed_pocket_is_infinite_and_a_real_gap_is_not(self):
        room = ["########",
                "#......#",
                "#......#",
                "#......#",
                "########"]
        fld = upd(memory(room))
        self.assertTrue(fld.closed_pocket((12, 12)))
        room[2] = "#...... "
        fld = upd(memory(room))
        self.assertFalse(fld.closed_pocket((12, 12)))

    def test_fog_is_dearer_than_seen_floor(self):
        mem = memory(["...."], safe=[(10, 10)])
        fld = upd(mem)
        self.assertEqual([fld.cost(c) for c in ((10, 10), (11, 10), (14, 10))], [field.VER, field.UNV, field.FOG])
        self.assertGreater(field.FOG, field.UNV)
        before = fld.val((13, 10))
        mem.cells.add((14, 10))  # туман оказался полом: цена и D меняются сразу, хотя клетка не стена
        self.assertEqual(upd(mem, 2).cost((14, 10)), field.UNV)
        self.assertEqual(fld.val((13, 10)), before - field.FOG + field.UNV)

    def test_vision_gap_in_thick_wall_is_expensive_but_open(self):
        # Блок 2x2 от центра (40): клетки (24,12),(25,12),(24,13),(25,13). Видна одна стена блока.
        mem = memory([])
        mem.cells |= {(22, 12), (23, 12), (22, 13), (23, 13)}
        mem.walls.add((24, 13))
        fld = upd(mem)
        self.assertEqual(fld.cost((24, 12)), field.WALLISH)
        mem.cells.add((24, 12))  # увидели: проход настоящий
        self.assertEqual(upd(mem, 2).cost((24, 12)), field.UNV)


CROSS = ["      #..#      ",
         "      #..#      ",
         "      #..#      ",
         "      #..#      ",
         "#######..#######",
         "................",
         "................",
         "################"]


class DoorTests(FlagCase):
    def _plan(self, mem, mice, turn=1):
        upd(mem, turn, mice)
        return fieldnav.plan_turn(mice, mem, set(), set())

    def test_three_explorers_split_at_three_way_junction(self):
        mem = memory(CROSS)
        plan = self._plan(mem, [mouse("a", (17, 15)), mouse("b", (18, 15)), mouse("c", (17, 16))])
        self.assertEqual(set(plan.roles.values()), {fieldnav.EXPLORER})
        sides = {"north" if d[1] == 10 else "west" if d[0] == 10 else "east" for d in plan.door.values()}
        self.assertEqual(sides, {"north", "west", "east"})

    def test_hysteresis_and_immediate_reassign_when_door_dies(self):
        fld = upd(memory(["...................."]))
        idx = fld.idx
        doors = [fieldnav.Door([idx((10, 10))], {idx((10, 10)): 1000}),
                 fieldnav.Door([idx((29, 10))], {idx((29, 10)): 1000})]
        pos = {"m": idx((19, 10))}
        reach = {"m": {idx((10, 10)): 11, idx((29, 10)): 10}}  # правая чуть ближе
        self.assertEqual(fieldnav.assign_doors(fld, pos, reach, doors, {}), {"m": idx((29, 10))})
        prev = {"m": idx((10, 10))}
        self.assertEqual(fieldnav.assign_doors(fld, pos, reach, doors, prev), {"m": idx((10, 10))})
        self.assertEqual(fieldnav.assign_doors(fld, pos, reach, doors[1:], prev), {"m": idx((29, 10))})
        doors[0].value[idx((10, 10))] = 1600  # прежняя стала заметно хуже
        self.assertEqual(fieldnav.assign_doors(fld, pos, reach, doors, prev), {"m": idx((29, 10))})

    def test_loaded_squad_still_gets_two_explorers_with_least_coins(self):
        mem = memory(CROSS)
        mice = [mouse("a", (17, 15), coins=4), mouse("b", (18, 15), coins=2),
                mouse("c", (17, 16), coins=6), mouse("d", (18, 16), coins=2)]
        plan = self._plan(mem, mice)
        self.assertEqual(set(plan.explorers), {"b", "d"})

    def test_carrier_does_not_wait_at_junction(self):
        mem = memory(CROSS, safe=[(x, y) for x in range(10, 26) for y in (15, 16)])
        mice = [mouse("a", (12, 15)), mouse("b", (24, 15)), mouse("c", (17, 16), coins=4)]
        plan = self._plan(mem, mice)
        path = fieldnav.follower_path(plan, mice[2], mem, set(), {}, set(), False)
        self.assertGreaterEqual(len(path), 5, path)  # ждать разведчиков на развилке дороже, чем ошибиться веткой

    def test_follower_descends_field_on_safe_layer(self):
        mem = memory(["....................", "...................."], safe=[(x, 10) for x in range(10, 25)])
        mice = [mouse("a", (28, 10)), mouse("f", (12, 10), coins=2)]
        plan = self._plan(mem, mice)
        self.assertEqual(plan.roles["f"], fieldnav.FOLLOWER)
        path = fieldnav.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertTrue(path)
        self.assertTrue(set(path) <= mem.verified_safe)
        fld = field.get(mem)
        self.assertLess(fld.val(path[-1]), fld.val((12, 10)))

    def test_mouse_on_active_trap_walks_away(self):
        mem = memory(["...................."])
        m = mouse("m", (15, 10))
        upd(mem, 9, [m], ({(15, 10)}, set(), set()))
        self.assertTrue(fieldnav.descend(m, (15, 10), mem, {(15, 10)}, {}))


class ClosedLoopTests(FlagCase):
    def test_no_oscillation_in_looping_rooms(self):
        # Две комнаты в кольце коридоров; выход — за дальней от центра дверью
        floor = set()

        def rect(x0, y0, x1, y1):
            floor.update((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))

        rect(31, 5, 40, 14)
        rect(5, 25, 14, 34)
        rect(13, 5, 31, 6)
        rect(13, 5, 14, 25)
        rect(35, 13, 36, 22)
        rect(13, 33, 36, 34)
        rect(35, 33, 36, 60)
        rect(35, 59, 42, 60)
        rect(41, 41, 42, 60)
        rect(39, 39, 43, 43)
        trace = []
        r = sim_maze.run(floor, 83, [(33, 7), (34, 7), (33, 9), (34, 9)], 150, trace=trace)
        self.assertEqual(r["out"], 4, r)
        self.assertLessEqual(r["last"], 80, r)
        for mid in trace[0]:
            way = [t[mid] for t in trace if mid in t]
            flips = sum(1 for i in range(2, len(way)) if way[i] == way[i - 2] != way[i - 1])
            self.assertLessEqual(flips, 2, (mid, way))

    def test_squad_leaves_dead_end_pocket_and_evacuates(self):
        floor, size, pocket, starts = sim_maze.pocket_map()
        trace = []
        r = sim_maze.run(floor, size, starts, 150, coins=(0, 0, 3, 4), trace=trace)
        spent = [sum(t.get(f"m{i}") in pocket for t in trace) for i in range(4)]
        self.assertEqual(r["out"], 4, (r, spent))
        self.assertLessEqual(max(spent), 40, spent)

    def test_flag_off_keeps_column(self):
        bot_config.configure("field=0")
        mem = MapMemory()
        st = {"roundId": "r-off", "turnNo": 1, "size": [81, 81], "cells": [[x, 10] for x in range(10, 30)],
              "mice": [mouse("a", (12, 10)), mouse("b", (13, 10)), mouse("c", (14, 10))]}
        plan_moves_with_paths(st, mem)
        self.assertIsNone(field.get(mem))
        self.assertIn("SCOUT", mem.mouse_roles.values())


class DomainEdgeTests(FlagCase):
    def test_descent_stuck_at_domain_edge_is_not_a_rail(self):
        # r20261212-152537, lab_3-4 19f8163a: стена у выхода подняла D в своих плитках, снаружи оно заморожено.
        # Спуск упирается в край домена; раньше это читалось как рельса впереди (+300 клеток) и мышь ходила кругами
        mem = memory([])
        mem.cells = {(x, 40) for x in range(130, 141)} | {(5, 5)}
        mem.walls = {(70, y) for y in range(20, 61)}
        fld = upd(mem, size=(161, 81))
        start, toll = fld.idx((138, 40)), {fld.idx((5, 5))}
        i = start
        while fld.g[fld.next(i)] < fld.g[i]:
            i = fld.next(i)
        self.assertFalse(fld.heap)
        self.assertNotIn(i, fld.exit_idx)  # спуск правда не дошёл
        self.assertEqual(fieldnav._rail_ahead(fld, start, toll, {}), 0)


if __name__ == "__main__":
    unittest.main()
