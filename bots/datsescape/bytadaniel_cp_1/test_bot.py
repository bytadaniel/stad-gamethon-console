from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

try:
    from .planner import MapMemory, plan_moves_with_paths
except ImportError:  # Running this test file directly from the checkpoint directory.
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
        # Передние мыши на y=111 должны шагнуть в неизвестность (y >= 112) в сторону центра (500, 500)
        self.assertTrue(any(d[1] >= 112 for d in dests))

    def test_dash_requires_stop_cell_aligned_with_facing(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(733, 742) for y in range(785, 793)]
        state = {
            "roundId": "r-1",
            "turnNo": 760,
            "cells": cells,
            "mice": [
                {
                    "id": "m-left",
                    "position": [739, 788],
                    "facing": "left",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 0, "cheese": 0},
                }
            ],
            "enemy": [
                {
                    "id": "e-1",
                    "position": [736, 788],
                    "seenBy": ["m-left"],
                    "immunityTurns": 0,
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        action = cmd["mice"][0]
        self.assertEqual(action.get("target"), "e-1")
        # stop_cell для facing=left и enemy=[736, 788] обязана быть [737, 788]
        self.assertEqual(action["path"][-2:], [[737, 788], [736, 788]])

    def test_evacuation_explores_around_wall_when_exit_in_fog(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-1",
            "turnNo": 590,
            "cells": [[494, 108], [495, 108], [495, 109], [496, 109]],
            "walls": [[497, 109], [495, 110], [496, 110], [497, 110]],
            "mice": [
                {
                    "id": "m-evac",
                    "position": [496, 109],
                    "facing": "down",
                    "speed": 5,
                    "hp": 25,
                    "pocket": {"coins": 2, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        self.assertTrue(cmd["mice"][0].get("path"), "must explore around wall toward exit")

    def test_breaks_oscillation_loop(self) -> None:
        mem = MapMemory()
        cells = [[754, 759], [755, 759], [755, 758], [755, 757], [755, 756], [755, 755], [753, 759]]
        walls = [[756, 755], [754, 755], [755, 754]]
        for t in range(1, 9):
            p = [754, 759] if t % 2 else [755, 755]
            st = {
                "roundId": "r-loop",
                "turnNo": t,
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m-loop", "position": p, "facing": "left", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}],
            }
            cmd, _ = plan_moves_with_paths(st, mem)
        # На 8-м ходе срабатывает детектор цикла и ведёт в новую клетку [752, 759] / [753, 759], а не назад в [755, 755]
        dest = cmd["mice"][0]["path"][-1]
        self.assertNotEqual(dest, [755, 755])

    def test_stops_on_5x5_exit_cell_instead_of_overshooting(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-exit",
            "turnNo": 300,
            "mapSize": [900, 900],
            "cells": [[450, y] for y in range(446, 455)],
            "mice": [
                {
                    "id": "m-exit",
                    "position": [450, 446],
                    "facing": "down",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 2, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        # 5x5 выход вокруг (450,450): y=448..452 — мышь должна остановиться на первой же клетке [450, 448], а не идти до 451
        self.assertEqual(cmd["mice"][0]["path"][-1], [450, 448])

    def test_avoids_ball_moving_6_cells_per_turn(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(440, 455) for y in range(300, 312)]
        state = {
            "roundId": "r-ball",
            "turnNo": 50,
            "mapSize": [900, 900],
            "cells": cells,
            "traps": [{"position": [445, 305], "type": "ball", "facing": "right", "active": True}],
            "mice": [
                {
                    "id": "m-ball",
                    "position": [450, 304],
                    "facing": "down",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 2, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        path = cmd["mice"][0].get("path") or []
        # Клетки [445..451, 305] на пути шара (скорость 6) не должны входить в путь
        for x in range(445, 452):
            self.assertNotIn([x, 305], path)

    def test_ring_breaker_finds_gate_along_long_wall(self) -> None:
        mem = MapMemory()
        # Длинная стена на y=250 от x=430 до x=470 с выходом в туман справа/слева на x=471
        cells = [[x, 249] for x in range(445, 471)]
        walls = [[x, 250] for x in range(430, 471)]
        state = {
            "roundId": "r-ring",
            "turnNo": 120,
            "mapSize": [900, 900],
            "cells": cells,
            "walls": walls,
            "mice": [
                {
                    "id": "m-ring",
                    "position": [450, 249],
                    "facing": "down",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 2, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        path = cmd["mice"][0].get("path") or []
        self.assertTrue(len(path) >= 1)
        # Мышь пошла вдоль кольца в сторону открытого прохода, а не осталась на [450, 249]
        self.assertNotEqual(path[-1], [450, 249])

    def test_avoids_ball_even_when_active_false(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(770, 782) for y in range(274, 286)]
        state = {
            "roundId": "r-ball-inactive",
            "turnNo": 291,
            "mapSize": [900, 900],
            "cells": cells,
            "traps": [{"position": [775, 278], "type": "ball", "facing": "down", "active": False}],
            "mice": [
                {
                    "id": "m-safe",
                    "position": [776, 276],
                    "facing": "left",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 0, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        path = cmd["mice"][0].get("path") or []
        for y in range(278, 285):
            self.assertNotIn([775, y], path)

    def test_avoids_remembered_ball_lane_when_not_visible(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(761, 766) for y in range(275, 286)]
        # Ход 404: увидели шар на x=763, он занесен в ball_lanes
        st1 = {
            "roundId": "r-lane",
            "turnNo": 404,
            "mapSize": [900, 900],
            "cells": cells,
            "traps": [{"position": [763, 280], "type": "ball", "facing": "up", "active": True}],
            "mice": [{"id": "m-1", "position": [762, 282], "facing": "left", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}],
        }
        plan_moves_with_paths(st1, mem)
        # Ход 408: шар скрылся из обзора (traps=[]), но рельса x=763 помнится
        st2 = {
            "roundId": "r-lane",
            "turnNo": 408,
            "mapSize": [900, 900],
            "cells": cells,
            "traps": [],
            "mice": [{"id": "m-1", "position": [763, 283], "facing": "left", "speed": 5, "hp": 75, "pocket": {"coins": 2, "cheese": 0}}],
        }
        cmd, _ = plan_moves_with_paths(st2, mem)
        path = cmd["mice"][0].get("path") or []
        # Мышь должна сойти с рельсы x=763 на x=762 вместо того чтобы идти вверх прямо по x=763
        self.assertTrue(len(path) >= 1)
        self.assertNotEqual(path[-1][0], 763)

    def test_prefers_verified_safe_highway(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-safe"
        # Две параллельные дорожки к (450, 450): на x=451 протоптанная безопасная магистраль (0.70), на x=450 — непроверенная (1.0)
        cells = [[x, y] for x in (450, 451) for y in range(435, 446)]
        for y in range(435, 446):
            mem.verified_safe.add((451, y))
        state = {
            "roundId": "r-safe",
            "turnNo": 200,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {
                    "id": "m-new",
                    "position": [450, 435],
                    "facing": "down",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 2, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        path = cmd["mice"][0].get("path") or []
        self.assertTrue(any(pt[0] == 451 for pt in path))

    def test_remembers_dropped_bag_when_ally_dies_in_fog(self) -> None:
        mem = MapMemory()
        cells_turn1 = [[x, 300] for x in range(400, 452)] + [[450, y] for y in range(300, 452)]
        st1 = {
            "roundId": "r-bag",
            "turnNo": 10,
            "mapSize": [900, 900],
            "cells": cells_turn1,
            "mice": [
                {"id": "m-dead", "position": [404, 300], "facing": "right", "speed": 5, "hp": 25, "pocket": {"coins": 4, "cheese": 0}, "equipment": {"boots": 1}},
                {"id": "m-ally", "position": [400, 300], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            ],
        }
        plan_moves_with_paths(st1, mem)
        # На 11 ходу m-dead умерла, и её клетка [404, 300] скрылась из обзора m-ally (путь в центр уже найден — Фаза 2)
        st2 = {
            "roundId": "r-bag",
            "turnNo": 11,
            "mapSize": [900, 900],
            "cells": [[x, 300] for x in range(399, 403)],
            "mice": [
                {"id": "m-ally", "position": [400, 300], "facing": "left", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}},
            ],
        }
        cmd, _ = plan_moves_with_paths(st2, mem)
        path = cmd["mice"][0].get("path") or []
        self.assertIn((404, 300), mem.equipment)
        self.assertEqual(path[-1], [404, 300])

    def test_assigns_squad_roles_and_increments_generations(self) -> None:
        mem = MapMemory()
        cells = [[x, 300] for x in range(100, 120)]
        mice = [
            {"id": f"m-{i}", "position": [100 + i, 300], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}
            for i in range(4)
        ]
        # Фаза 1: путь до (450, 450) ещё не найден — все работают только на поиск пути (PATHFINDER)
        st1 = {"roundId": "r-gen", "turnNo": 1, "mapSize": [900, 900], "cells": cells, "mice": mice}
        plan_moves_with_paths(st1, mem)
        self.assertEqual(mem.generation, 1)
        self.assertFalse(mem.exit_route_ready)
        self.assertEqual(set(mem.mouse_roles.values()), {"PATHFINDER"})

        # Фаза 2: путь к выходу проложен (клетки достигают 450, 450) — включаются 4 роли отряда
        bridge_cells = cells + [[x, 300] for x in range(120, 451)] + [[450, y] for y in range(300, 451)]
        st_ready = {"roundId": "r-gen", "turnNo": 5, "mapSize": [900, 900], "cells": bridge_cells, "mice": mice}
        plan_moves_with_paths(st_ready, mem)
        self.assertTrue(mem.exit_route_ready)
        self.assertEqual(set(mem.mouse_roles.values()), {"PATHFINDER", "SCOUT", "GUARDIAN", "CARRIER"})

        # Отряд погиб (mice=[]) и заспавнился на новом месте — поколение стало 2
        st_dead = {"roundId": "r-gen", "turnNo": 20, "mapSize": [900, 900], "cells": bridge_cells, "mice": []}
        plan_moves_with_paths(st_dead, mem)
        st_respawn = {
            "roundId": "r-gen",
            "turnNo": 25,
            "mapSize": [900, 900],
            "cells": [[x, 700] for x in range(800, 810)],
            "mice": [{"id": "m-0", "position": [800, 700], "facing": "left", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}],
        }
        plan_moves_with_paths(st_respawn, mem)
        self.assertEqual(mem.generation, 2)

    def test_stops_on_coin_along_path_to_pick_it_up(self) -> None:
        mem = MapMemory()
        state = {
            "roundId": "r-pickup",
            "turnNo": 100,
            "mapSize": [900, 900],
            "cells": [[450, y] for y in range(400, 415)],
            "coins": [[450, 403, 1]],
            "mice": [
                {
                    "id": "m-p",
                    "position": [450, 401],
                    "facing": "down",
                    "speed": 5,
                    "hp": 100,
                    "pocket": {"coins": 4, "cheese": 0},
                }
            ],
        }
        cmd, _ = plan_moves_with_paths(state, mem)
        # Монета лежит прямо на [450, 403] по пути к центру — мышь обязана остановиться ровно на ней
        self.assertEqual(cmd["mice"][0]["path"][-1], [450, 403])

    def test_leader_invariant_keeps_pathfinder_when_all_have_coins(self) -> None:
        mem = MapMemory()
        cells = [[x, 150] for x in range(540, 560)]
        mice = [
            {"id": f"m-{i}", "position": [540 + i, 150], "facing": "left", "speed": 5, "hp": 100, "pocket": {"coins": 2, "cheese": 0}}
            for i in range(4)
        ]
        st = {"roundId": "r-lead", "turnNo": 644, "mapSize": [900, 900], "cells": cells, "mice": mice}
        plan_moves_with_paths(st, mem)
        self.assertIn("PATHFINDER", set(mem.mouse_roles.values()))

    def test_uses_teleport_as_emergency_escape_when_stuck(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-tp"
        mem.known_teleports[(501, 500)] = 10
        mem.known_traps[(501, 500)] = 10
        # Заперты стенами везде кроме активного телепорта (501, 500)
        cells = [[500, 500], [501, 500]]
        walls = [[499, 500], [500, 499], [500, 501], [502, 500], [501, 499], [501, 501]]
        mem.last_pos["m-tp"] = (500, 500)
        mem.stuck_turns["m-tp"] = 2
        st = {
            "roundId": "r-tp",
            "turnNo": 30,
            "mapSize": [900, 900],
            "cells": cells,
            "walls": walls,
            "mice": [{"id": "m-tp", "position": [500, 500], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        self.assertEqual(cmd["mice"][0].get("path"), [[501, 500]])

    def test_recall_lonely_empty_dying_mouse_far_from_exit(self) -> None:
        mem = MapMemory()
        st = {
            "roundId": "r-rec",
            "turnNo": 200,
            "mapSize": [900, 900],
            "cells": [[100, 100]],
            "mice": [{"id": "m-rec", "position": [100, 100], "facing": "right", "speed": 5, "hp": 25, "pocket": {"coins": 0, "cheese": 0}}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        self.assertTrue(cmd.get("recall"))
        self.assertTrue(cmd["mice"][0].get("path"))

    def test_gang_kill_focus_fires_isolated_enemy_with_distinct_stops(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-gang"
        mem.exit_route_ready = True
        cells = [[x, y] for x in range(495, 506) for y in range(495, 506)]
        st = {
            "roundId": "r-gang",
            "turnNo": 120,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": "m-back", "position": [496, 500], "facing": "right", "speed": 5, "hp": 70, "pocket": {"coins": 1, "cheese": 0}},
                {"id": "m-side", "position": [500, 497], "facing": "down", "speed": 5, "hp": 80, "pocket": {"coins": 1, "cheese": 0}},
                {"id": "m-front", "position": [503, 500], "facing": "left", "speed": 5, "hp": 80, "pocket": {"coins": 1, "cheese": 0}},
            ],
            "enemy": [
                {"id": "e-solo", "position": [500, 500], "facing": "right", "hp": 100, "seenBy": ["m-back", "m-side", "m-front"], "immunityTurns": 0}
            ],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        dashes = [c for c in cmd["mice"] if c.get("target") == "e-solo"]
        self.assertEqual(len(dashes), 3)
        stops = {tuple(d["path"][-2]) for d in dashes}
        self.assertEqual(stops, {(499, 500), (500, 499), (501, 500)})

    def test_gang_kill_uses_boost_for_finishing_dash_when_far(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-gang-boost"
        mem.exit_route_ready = True
        cells = [[x, y] for x in range(495, 503) for y in range(488, 503)]
        st = {
            "roundId": "r-gang-boost",
            "turnNo": 130,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": "m-back", "position": [497, 500], "facing": "right", "speed": 5, "hp": 90, "pocket": {"coins": 1, "cheese": 0}},
                {"id": "m-boost", "position": [500, 489], "facing": "down", "speed": 5, "hp": 100, "pocket": {"coins": 1, "cheese": 1}},
            ],
            "enemy": [
                {"id": "e-solo", "position": [500, 500], "facing": "right", "hp": 80, "seenBy": ["m-back", "m-boost"], "immunityTurns": 0}
            ],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        by_id = {c["id"]: c for c in cmd["mice"]}
        self.assertEqual(by_id["m-back"].get("target"), "e-solo")
        self.assertEqual(by_id["m-boost"].get("target"), "e-solo")
        self.assertTrue(by_id["m-boost"].get("boost"))

    def test_gang_does_not_swarm_when_enemy_has_allies_nearby(self) -> None:
        mem = MapMemory()
        cells = [[x, y] for x in range(495, 506) for y in range(495, 506)]
        st = {
            "roundId": "r-no-gang",
            "turnNo": 140,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": "m-1", "position": [497, 500], "facing": "right", "speed": 5, "hp": 80, "pocket": {"coins": 2, "cheese": 0}},
                {"id": "m-2", "position": [500, 497], "facing": "down", "speed": 5, "hp": 80, "pocket": {"coins": 2, "cheese": 0}},
            ],
            "enemy": [
                {"id": "e-1", "position": [500, 500], "facing": "right", "hp": 80, "seenBy": ["m-1", "m-2"], "immunityTurns": 0},
                {"id": "e-2", "position": [502, 501], "facing": "left", "hp": 100, "seenBy": ["m-1"], "immunityTurns": 0},
                {"id": "e-3", "position": [501, 502], "facing": "up", "hp": 100, "seenBy": ["m-2"], "immunityTurns": 0},
            ],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        self.assertFalse(any(c.get("target") for c in cmd["mice"]))

    def test_recall_does_not_create_phantom_bag_and_never_triggers_with_coins(self) -> None:
        mem = MapMemory()
        # 1. Мышь с монетой при HP=25 не должна отзываться (иначе лут сгорит)
        st_with_coin = {
            "roundId": "r-rec-loot",
            "turnNo": 200,
            "mapSize": [900, 900],
            "cells": [[100, 100], [101, 100]],
            "mice": [{"id": "m-loot", "position": [100, 100], "facing": "right", "speed": 5, "hp": 25, "pocket": {"coins": 1, "cheese": 0}}],
        }
        cmd1, _ = plan_moves_with_paths(st_with_coin, mem)
        self.assertFalse(cmd1["mice"][0].get("recall"))

        # 2. После отзыва пустой мыши с сыром не должен создаваться фантомный мешок на месте отзыва
        mem2 = MapMemory()
        st_empty = {
            "roundId": "r-rec-empty",
            "turnNo": 200,
            "mapSize": [900, 900],
            "cells": [[100, 100]],
            "mice": [{"id": "m-empty", "position": [100, 100], "facing": "right", "speed": 5, "hp": 25, "pocket": {"coins": 0, "cheese": 0}}],
        }
        cmd2, _ = plan_moves_with_paths(st_empty, mem2)
        self.assertTrue(cmd2.get("recall"))
        self.assertTrue(cmd2["mice"][0].get("path"))
        st_next = {
            "roundId": "r-rec-empty",
            "turnNo": 201,
            "mapSize": [900, 900],
            "cells": [[50, 50]],
            "mice": [],
        }
        plan_moves_with_paths(st_next, mem2)
        self.assertNotIn((100, 100), mem2.equipment)

    def test_role_prefers_matching_equipment_and_reserves_cheese(self) -> None:
        from planner import _equipment_role_score

        # GUARDIAN предпочитает armor, CARRIER — belts, PATHFINDER/SCOUT — boots/caps
        self.assertGreater(_equipment_role_score("armors", "GUARDIAN"), _equipment_role_score("belts", "GUARDIAN"))
        self.assertGreater(_equipment_role_score("belts", "CARRIER"), _equipment_role_score("armors", "CARRIER"))
        self.assertGreater(_equipment_role_score("boots", "PATHFINDER"), _equipment_role_score("belts", "PATHFINDER"))

        # Мышь с 0 сыра даже при 100 HP и 1 монете в Фазе 2 подберёт близкий сыр на пути к центру
        mem = MapMemory()
        mem.round_id = "r-ch"
        mem.exit_route_ready = True
        cells = [[450, y] for y in range(400, 451)] + [[451, 405], [452, 405]]
        st = {
            "roundId": "r-ch",
            "turnNo": 100,
            "mapSize": [900, 900],
            "cells": cells,
            "cheese": [[452, 405, 1]],
            "mice": [{"id": "m-c", "position": [450, 405], "facing": "down", "speed": 5, "hp": 100, "pocket": {"coins": 1, "cheese": 0}}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        self.assertEqual(cmd["mice"][0]["path"][-1], [452, 405])

    def test_phase1_ignores_side_coins_until_exit_route_found(self) -> None:
        mem = MapMemory()
        cells = [[x, 100] for x in range(100, 115)] + [[100, y] for y in range(100, 112)]
        # Монета далеко в стороне назад ([100, 104]), выход (450, 450) ещё не найден
        st = {
            "roundId": "r-p1",
            "turnNo": 20,
            "mapSize": [900, 900],
            "cells": cells,
            "coins": [[100, 100, 3]],
            "mice": [{"id": "m-p1", "position": [103, 100], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 1}}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        path = cmd["mice"][0]["path"]
        self.assertFalse(mem.exit_route_ready)
        # Идёт вперёд к центру (x > 103), а не разворачивается назад за боковой монетой [100, 100]
        self.assertGreater(path[-1][0], 103)

    def test_fragile_mouse_without_cap_avoids_unverified_cells(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-frag"
        # Две дороги в сторону выхода (450, 450): x=440 — непроверенная (1 шаг), x=441 — verified_safe
        cells = [[x, y] for x in (440, 441) for y in range(420, 430)]
        for y in range(420, 430):
            mem.verified_safe.add((441, y))
        st = {
            "roundId": "r-frag",
            "turnNo": 50,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": "m-fragile", "position": [440, 420], "facing": "down", "speed": 5, "hp": 50, "pocket": {"coins": 0, "cheese": 0}},
                {"id": "m-tank", "position": [441, 428], "facing": "down", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 1}},
            ],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        by_id = {c["id"]: c for c in cmd["mice"]}
        # Раненая 50 HP без каски обязана уйти на проверенную тропу x=441, а не идти по непроверенной x=440
        self.assertTrue(all(pt[0] == 441 for pt in by_id["m-fragile"]["path"]))

    def test_hydrate_from_jsonl_restores_pits_across_restarts(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            log_p = Path(tmp) / "round.jsonl"
            f1 = {
                "roundId": "r-hyd",
                "turnNo": 10,
                "mapSize": [900, 900],
                "cells": [[x, 400] for x in range(400, 406)],
                "mice": [{"id": "m1", "position": [400, 400], "facing": "right", "speed": 5, "hp": 100}],
                "bot_paths": {"m1": [[400, 400], [401, 400], [402, 400]]},
            }
            f2 = {
                "roundId": "r-hyd",
                "turnNo": 11,
                "mapSize": [900, 900],
                "cells": [[x, 400] for x in range(400, 406)],
                "moves": [{"mouseId": "m1", "reason": "trap", "steps": 1, "position": [401, 400]}],
                "mice": [{"id": "m1", "position": [401, 400], "facing": "right", "speed": 5, "hp": 50}],
            }
            log_p.write_text(json.dumps(f1) + "\n" + json.dumps(f2) + "\n", encoding="utf-8")

            mem_new = MapMemory()
            restored = mem_new.hydrate_from_jsonl(log_p, "r-hyd")
            self.assertEqual(restored, 2)
            self.assertIn((401, 400), mem_new.known_pits)

    def test_breaks_wide_corridor_pendulum_and_avoids_dead_end_astar(self) -> None:
        mem = MapMemory()
        # Уже открытый тупиковый карман (340, 350..360) ближе к (450, 450), но за стеной y=361 тупик,
        # а реальный выход в туман находится сверху справа (x=341, y=350)
        cells = [[340, y] for y in range(350, 361)]
        walls = [[339, y] for y in range(350, 362)] + [[341, y] for y in range(351, 362)] + [[340, 349], [340, 361]]
        # Прогоняем 10 ходов широкого маятника (уникальных точек > 4, так что старый len(set)<=4 не срабатывал!)
        osc_positions = [
            [340, 350], [340, 353], [340, 356], [340, 359], [340, 360],
            [340, 357], [340, 354], [340, 351], [340, 353], [340, 350],
        ]
        cmd = {}
        for idx, pos in enumerate(osc_positions, start=1):
            st = {
                "roundId": "r-pendulum",
                "turnNo": idx,
                "mapSize": [900, 900],
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m-p", "position": pos, "facing": "down", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 1}}],
            }
            cmd, _ = plan_moves_with_paths(st, mem)
        dest = cmd["mice"][0]["path"][-1]
        # Не должен идти обратно вниз в уже открытый тупик [340, 360] — должен пойти вправо к [341, 350]
        self.assertEqual(dest, [341, 350])

    def test_phase1_recalls_immediately_when_squad_reduced_to_last_mouse(self) -> None:
        mem = MapMemory()
        cells = [[x, 100] for x in range(100, 115)]
        st_squad = {
            "roundId": "r-solo-rec",
            "turnNo": 10,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": f"m-{i}", "position": [100 + i, 100], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}
                for i in range(4)
            ],
        }
        plan_moves_with_paths(st_squad, mem)
        # Потеряли 3 из 4 мышей, осталась последняя (даже на 100 HP) далеко от выхода — recall ради 10 свежих
        st_one = {
            "roundId": "r-solo-rec",
            "turnNo": 25,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [
                {"id": "m-0", "position": [112, 100], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 1, "cheese": 0}}
            ],
        }
        cmd, _ = plan_moves_with_paths(st_one, mem)
        self.assertTrue(cmd.get("recall"))
        self.assertTrue(cmd["mice"][0].get("path"))

    def test_new_generation_routes_to_existing_deep_drill_via_ring(self) -> None:
        mem = MapMemory()
        # Поколение 1 уже пробурило глубокий прорыв к центру в [330, 380] (d=190 от 450,450)
        old_cells = [[330, y] for y in range(380, 405)]
        st_old = {
            "roundId": "r-ring-reuse",
            "turnNo": 50,
            "mapSize": [900, 900],
            "cells": old_cells,
            "mice": [{"id": "m-old", "position": [330, 380], "facing": "down", "speed": 5, "hp": 100}],
        }
        plan_moves_with_paths(st_old, mem)
        # Поколение 1 погибло, Поколение 2 заспавнилось сбоку на [150, 380] (d=370)
        plan_moves_with_paths({"roundId": "r-ring-reuse", "turnNo": 55, "mapSize": [900, 900], "cells": old_cells, "mice": []}, mem)
        new_cells = [[x, 380] for x in range(150, 165)]
        st_new = {
            "roundId": "r-ring-reuse",
            "turnNo": 60,
            "mapSize": [900, 900],
            "cells": new_cells,
            "mice": [{"id": "m-new", "position": [150, 380], "facing": "right", "speed": 5, "hp": 100}],
        }
        cmd, _ = plan_moves_with_paths(st_new, mem)
        dest = cmd["mice"][0]["path"][-1]
        # Идёт по кольцу строго к старому бурению [330, 380] (вправо по x > 150, без лишнего увода вниз)
        self.assertGreater(dest[0], 150)
        self.assertEqual(dest[1], 380)

    def test_fragile_mouse_avoids_stepping_into_enemy_dash_range(self) -> None:
        mem = MapMemory()
        mem.round_id = "r-evade"
        # Раненая 50 HP мышь на [430, 420] идёт к выходу (450, 450). Впереди на [430, 424] враг с CD=0,
        # а справа на x=435 есть безопасный обход в сторону выхода.
        cells = [[x, y] for x in range(429, 442) for y in range(419, 435)]
        for x in range(429, 442):
            for y in range(419, 435):
                mem.verified_safe.add((x, y))
        st = {
            "roundId": "r-evade",
            "turnNo": 100,
            "mapSize": [900, 900],
            "cells": cells,
            "mice": [{"id": "m-frag", "position": [430, 420], "facing": "down", "speed": 5, "hp": 50, "pocket": {"coins": 0, "cheese": 0}}],
            "enemy": [{"id": "e-1", "position": [430, 424], "facing": "up", "hp": 100, "dashCooldown": 0, "seenBy": ["m-frag"]}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        dest = cmd["mice"][0]["path"][-1]
        # Не должна идти в упор к врагу [430, 424] — должна уйти в обход по дуге
        self.assertNotEqual(dest[0], 430)
        self.assertGreater(abs(dest[0] - 430) + abs(dest[1] - 424), 3)

    def test_phase1_pathfinder_with_full_hp_still_grabs_reserve_cheese(self) -> None:
        mem = MapMemory()
        # Фаза 1: путь до (450, 450) ещё не найден, мышь PATHFINDER со 100 HP и 0 сыра видит сыр рядом
        cells = [[x, 100] for x in range(100, 115)] + [[103, y] for y in range(100, 106)]
        st = {
            "roundId": "r-p1-cheese",
            "turnNo": 20,
            "mapSize": [900, 900],
            "cells": cells,
            "cheese": [[103, 104, 1]],
            "mice": [{"id": "m-pf", "position": [103, 100], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}],
        }
        cmd, _ = plan_moves_with_paths(st, mem)
        self.assertFalse(mem.exit_route_ready)
        self.assertEqual(cmd["mice"][0]["path"][-1], [103, 104])


if __name__ == "__main__":
    unittest.main()
