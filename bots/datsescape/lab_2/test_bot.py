from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as bot_config  # noqa: E402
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
        cells_turn1 = [[x, 300] for x in range(400, 412)]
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
        # На 11 ходу m-dead умерла, и её клетка [404, 300] скрылась из обзора m-ally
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
        # legacy-роли PATHFINDER/SCOUT/...: колонна (D) меняет метки на SCOUT/FOLLOWER
        for flag in ("column", "field"):
            self.addCleanup(setattr, bot_config.FLAGS, flag, getattr(bot_config.FLAGS, flag))
            setattr(bot_config.FLAGS, flag, False)
        mem = MapMemory()
        cells = [[x, 300] for x in range(100, 120)]
        mice = [
            {"id": f"m-{i}", "position": [100 + i, 300], "facing": "right", "speed": 5, "hp": 100, "pocket": {"coins": 0, "cheese": 0}}
            for i in range(4)
        ]
        st1 = {"roundId": "r-gen", "turnNo": 1, "mapSize": [900, 900], "cells": cells, "mice": mice}
        plan_moves_with_paths(st1, mem)
        self.assertEqual(mem.generation, 1)
        self.assertEqual(set(mem.mouse_roles.values()), {"PATHFINDER", "SCOUT", "GUARDIAN", "CARRIER"})

        # Отряд погиб (mice=[]) и заспавнился на новом месте — поколение стало 2
        st_dead = {"roundId": "r-gen", "turnNo": 20, "mapSize": [900, 900], "cells": cells, "mice": []}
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
        # legacy-роли PATHFINDER/SCOUT/...: колонна (D) меняет метки на SCOUT/FOLLOWER
        for flag in ("column", "field"):
            self.addCleanup(setattr, bot_config.FLAGS, flag, getattr(bot_config.FLAGS, flag))
            setattr(bot_config.FLAGS, flag, False)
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
        # recall — поле верхнего уровня команды (OpenAPI command.Player), не мыши
        self.assertTrue(cmd.get("recall"))
        self.assertEqual([c["id"] for c in cmd["mice"]], ["m-rec"])
        self.assertNotIn("path", cmd["mice"][0])


if __name__ == "__main__":
    unittest.main()
