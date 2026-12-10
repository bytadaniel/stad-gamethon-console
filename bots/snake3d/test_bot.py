"""Юнит-тесты для бота Snake3D."""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from bot import RateLimiter, RoundManager, SuspiciousTracker, append_jsonl  # noqa: E402
from pathfinder import allowed_directions, plan_moves, predict_next_state  # noqa: E402


class Snake3DBotTests(unittest.TestCase):
    def test_avoids_180_reverse_and_routes_around_fence_in_3d(self) -> None:
        snake = {
            "id": "s1",
            "direction": [1, 0, 0],
            "oldDirection": [1, 0, 0],
            "geometry": [[5, 5, 5], [4, 5, 5]],
            "status": "alive",
        }
        dirs = allowed_directions(snake)
        self.assertNotIn((-1, 0, 0), dirs)
        self.assertEqual(len(dirs), 5)

        state = {
            "mapSize": [20, 20, 20],
            "fences": [[6, 5, 5]],
            "snakes": [snake],
            "enemies": [],
            "food": [{"c": [8, 5, 5], "points": 20, "type": 0}],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        self.assertEqual(len(cmds), 1)
        d = tuple(cmds[0]["direction"])
        self.assertNotEqual(d, (1, 0, 0))  # впереди стена [6, 5, 5]
        self.assertNotEqual(d, (-1, 0, 0))  # разворот запрещён
        self.assertIn(d, [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])

    def test_ignores_suspicious_food_and_picks_positive_food(self) -> None:
        state = {
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[10, 10, 10]],
                    "status": "alive",
                }
            ],
            "enemies": [],
            "food": [
                {"c": [11, 10, 10], "points": 0, "type": 2},
                {"c": [10, 13, 10], "points": 15, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": [[11, 10, 10]]},
        }
        cmds = plan_moves(state)
        self.assertEqual(cmds, [{"id": "s1", "direction": [0, 1, 0]}])

    def test_coordinates_multiple_snakes_without_collision(self) -> None:
        state = {
            "mapSize": [20, 20, 20],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[5, 5, 5]],
                    "status": "alive",
                },
                {
                    "id": "s2",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[7, 5, 5]],
                    "status": "alive",
                },
            ],
            "enemies": [],
            "food": [
                {"c": [6, 5, 5], "points": 10, "type": 0},
                {"c": [7, 8, 5], "points": 10, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        self.assertEqual(len(cmds), 2)
        next_pos_1 = (5 + cmds[0]["direction"][0], 5 + cmds[0]["direction"][1], 5 + cmds[0]["direction"][2])
        next_pos_2 = (7 + cmds[1]["direction"][0], 5 + cmds[1]["direction"][1], 5 + cmds[1]["direction"][2])
        self.assertNotEqual(next_pos_1, next_pos_2)

    def test_rate_limiter_enforces_spacing(self) -> None:
        limiter = RateLimiter(max_rps=2.0)  # максимум 2 запроса за 1.02s, 3-й ждёт окно
        t0 = time.monotonic()
        limiter.acquire()
        limiter.acquire()
        limiter.acquire()
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.95)

    def test_predict_next_state_advances_snake_and_grows_on_food(self) -> None:
        state = {
            "mapSize": [20, 20, 20],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [1, 0, 0],
                    "oldDirection": [1, 0, 0],
                    "geometry": [[5, 5, 5], [4, 5, 5]],
                    "status": "alive",
                }
            ],
            "food": [{"c": [6, 5, 5], "points": 10, "type": 0}],
        }
        nxt = predict_next_state(state, [{"id": "s1", "direction": [1, 0, 0]}])
        self.assertEqual(nxt["snakes"][0]["geometry"], [[6, 5, 5], [5, 5, 5], [4, 5, 5]])

    def test_avoids_own_and_enemy_bodies_and_routes_around_wall(self) -> None:
        # Стена 3x3 по Y и Z на X=6 перекрывает прямой путь от [5,5,5] к [8,5,5]
        wall = [[6, y, z] for y in (4, 5, 6) for z in (4, 5, 6)]
        state = {
            "mapSize": [20, 20, 20],
            "fences": wall,
            "snakes": [
                {
                    "id": "s1",
                    "direction": [1, 0, 0],
                    "oldDirection": [1, 0, 0],
                    "geometry": [[5, 5, 5], [4, 5, 5]],
                    "status": "alive",
                },
                {
                    "id": "s2",
                    "direction": [0, 1, 0],
                    "oldDirection": [0, 1, 0],
                    "geometry": [[5, 6, 5], [5, 7, 5]],
                    "status": "alive",
                },
            ],
            "enemies": [
                {
                    "geometry": [[5, 4, 5], [5, 3, 5]],
                    "status": "alive",
                    "kills": 0,
                }
            ],
            "food": [{"c": [8, 5, 5], "points": 30, "type": 0}],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        s1_dir = tuple(next(c["direction"] for c in cmds if c["id"] == "s1"))
        # [6,5,5] стена, [4,5,5] разворот, [5,6,5] своя змейка s2, [5,4,5] враг -> остаётся только Z!
        self.assertIn(s1_dir, [(0, 0, 1), (0, 0, -1)])

    def test_abandons_food_if_enemy_is_closer_and_picks_another(self) -> None:
        state = {
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[5, 5, 5]],
                    "status": "alive",
                }
            ],
            "enemies": [
                {
                    "geometry": [[9, 5, 5], [10, 5, 5]],
                    "status": "alive",
                    "kills": 0,
                }
            ],
            "food": [
                {"c": [8, 5, 5], "points": 20, "type": 0},
                {"c": [5, 10, 5], "points": 15, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        self.assertEqual(cmds, [{"id": "s1", "direction": [0, 1, 0]}])

    def test_longer_snake_gets_priority_for_food_and_path(self) -> None:
        # Короткая s_short стоит первой в списке, но длинная s_long должна первой забрать ближайший мандарин [6,5,5]
        state = {
            "mapSize": [20, 20, 20],
            "fences": [],
            "snakes": [
                {
                    "id": "s_short",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[7, 5, 5]],
                    "status": "alive",
                },
                {
                    "id": "s_long",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[5, 5, 5], [4, 5, 5], [3, 5, 5], [2, 5, 5]],
                    "status": "alive",
                },
            ],
            "enemies": [],
            "food": [
                {"c": [6, 5, 5], "points": 20, "type": 0},
                {"c": [7, 8, 5], "points": 10, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        by_id = {c["id"]: c["direction"] for c in cmds}
        # Длинная змейка первой забирает [6,5,5] -> шаг [1,0,0]
        self.assertEqual(by_id["s_long"], [1, 0, 0])
        # Короткая не лезет в [6,5,5], а идёт к [7,8,5] -> шаг [0,1,0]
        self.assertEqual(by_id["s_short"], [0, 1, 0])

    def test_3step_chain_prefers_high_points_per_step_over_cheap_nearest(self) -> None:
        # Слева [-x] в 2 шагах дешёвая одиночка (5 очков, 5/2 = 2.5 pts/step)
        # Справа [+x] в 4 шагах цепочка из 3 жирных монеток (100+100+100 за 6 шагов -> >40 pts/step!)
        state = {
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[10, 10, 10]],
                    "status": "alive",
                }
            ],
            "enemies": [],
            "food": [
                {"c": [8, 10, 10], "points": 5, "type": 0},
                {"c": [14, 10, 10], "points": 100, "type": 0},
                {"c": [15, 10, 10], "points": 100, "type": 0},
                {"c": [16, 10, 10], "points": 100, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        self.assertEqual(cmds, [{"id": "s1", "direction": [1, 0, 0]}])

    def test_enemy_moving_away_from_food_does_not_scare_us_off(self) -> None:
        # Враг в [10,5,5] формально в 2 шагах от [8,5,5], но летит в +X (прочь от мандарина)
        state = {
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[5, 5, 5]],
                    "status": "alive",
                }
            ],
            "enemies": [
                {
                    "geometry": [[10, 6, 5], [9, 6, 5], [8, 6, 5], [7, 6, 5]],
                    "status": "alive",
                    "kills": 0,
                }
            ],
            "food": [
                {"c": [8, 5, 5], "points": 50, "type": 0},
                {"c": [5, 10, 5], "points": 10, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        self.assertEqual(cmds, [{"id": "s1", "direction": [1, 0, 0]}])

    def test_own_snakes_yield_closer_food_and_do_not_block_each_other(self) -> None:
        # s_long в 10 шагах от вкусного [15,5,5], но s_short всего в 2 шагах от него
        state = {
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s_long",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[5, 5, 5], [4, 5, 5], [3, 5, 5]],
                    "status": "alive",
                },
                {
                    "id": "s_short",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[13, 5, 5]],
                    "status": "alive",
                },
            ],
            "enemies": [],
            "food": [
                {"c": [15, 5, 5], "points": 200, "type": 0},
                {"c": [5, 8, 5], "points": 40, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": []},
        }
        cmds = plan_moves(state)
        by_id = {c["id"]: c["direction"] for c in cmds}
        # s_long уступает [15,5,5] и идёт к [5,8,5] (+Y), а s_short забирает [15,5,5] (+X)
        self.assertEqual(by_id["s_long"], [0, 1, 0])
        self.assertEqual(by_id["s_short"], [1, 0, 0])

    def test_collect_suspicious_within_radius_and_tracks_net_delta(self) -> None:
        state_t1 = {
            "turn": 10,
            "points": 100,
            "mapSize": [30, 30, 30],
            "fences": [],
            "snakes": [
                {
                    "id": "s1",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[10, 10, 10]],
                    "status": "alive",
                    "deathCount": 0,
                },
                {
                    "id": "s2",
                    "direction": [0, 0, 0],
                    "oldDirection": [0, 0, 0],
                    "geometry": [[20, 20, 20]],
                    "status": "alive",
                    "deathCount": 0,
                },
            ],
            "enemies": [],
            "food": [
                {"c": [11, 10, 10], "points": 0, "type": 2},
                {"c": [21, 20, 20], "points": 25, "type": 0},
            ],
            "specialFood": {"golden": [], "suspicious": [[11, 10, 10]]},
        }
        cmds = plan_moves(state_t1, collect_suspicious_radius=5)
        by_id = {c["id"]: c["direction"] for c in cmds}
        # s1 идёт в [11,10,10] за фиолетовой штукой
        self.assertEqual(by_id["s1"], [1, 0, 0])

        tracker = SuspiciousTracker()
        tracker.update(state_t1)

        # На следующем тике s1 съела фиолетовую (-80 очков), а s2 съела обычную (+25 очков): итог 100 - 80 + 25 = 45
        state_t2 = {
            "turn": 11,
            "points": 45,
            "mapSize": [30, 30, 30],
            "snakes": [
                {"id": "s1", "geometry": [[11, 10, 10], [10, 10, 10]], "status": "alive", "deathCount": 0},
                {"id": "s2", "geometry": [[21, 20, 20], [20, 20, 20]], "status": "alive", "deathCount": 0},
            ],
            "food": [],
            "specialFood": {"golden": [], "suspicious": []},
        }
        delta = tracker.update(state_t2)
        self.assertEqual(delta, -80)
        self.assertEqual(tracker.count, 1)
        self.assertEqual(tracker.total_delta, -80)

    def test_round_manager_detects_end_and_switches_output_prefix(self) -> None:
        base = Path("samples/recordings/snake3d_pybot_1.jsonl")
        mgr = RoundManager(base)
        self.assertEqual(mgr.current_path, base)

        # Раунд 1: обычный прогресс ходов и те же id змеек
        self.assertFalse(mgr.on_state({"turn": 100, "snakes": [{"id": "s1"}]}))
        self.assertFalse(mgr.on_state({"turn": 101, "snakes": [{"id": "s1"}]}))
        self.assertEqual(mgr.round_num, 1)

        # Ошибка окончания раунда
        self.assertTrue(mgr.on_round_ended_error("HTTP 400: no active round"))

        # Старт раунда 2 (новый id / сброс turn) -> новый файл с префиксом r2_...
        self.assertTrue(mgr.on_state({"turn": 0, "snakes": [{"id": "s2"}]}))
        self.assertEqual(mgr.round_num, 2)
        self.assertTrue(mgr.current_path.name.startswith("r2_"))
        self.assertTrue(mgr.current_path.name.endswith("_snake3d_pybot_1.jsonl"))

        # Сброс turn без явной ошибки (прямой переход 3598 -> 0) тоже переключает на r3_...
        self.assertFalse(mgr.on_state({"turn": 50, "snakes": [{"id": "s2"}]}))
        self.assertTrue(mgr.on_state({"turn": 0, "snakes": [{"id": "s3"}]}))
        self.assertEqual(mgr.round_num, 3)
        self.assertTrue(mgr.current_path.name.startswith("r3_"))

    def test_append_jsonl_writes_parseable_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            append_jsonl(out, {"turn": 5, "points": 12})
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["turn"], 5)


if __name__ == "__main__":
    unittest.main()
