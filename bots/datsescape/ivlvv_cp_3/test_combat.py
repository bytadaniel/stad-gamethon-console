from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import combat  # noqa: E402
import config  # noqa: E402
from planner import MapMemory, plan_moves_with_paths  # noqa: E402


def _mem(cells, walls=frozenset(), roles=None):
    cells = set(cells)
    return SimpleNamespace(
        walls=set(walls), cells=cells, exit_cells=set(), round_id="r", mouse_roles=roles or {}, verified_safe=cells
    )


def _mouse(mid, pos, hp=100, coins=0, facing="up", armor=0):
    return {
        "id": mid, "position": list(pos), "facing": facing, "hp": hp, "speed": 5,
        "pocket": {"coins": coins, "cheese": 0},
        "equipment": {"boots": 0, "belt": 0, "armor": armor, "cap": 0},
    }


def _enemy(eid, pos, facing="right", hp=100, dcd=0, imm=0, seen_by=()):
    return {"id": eid, "position": list(pos), "facing": facing, "hp": hp, "dashCooldown": dcd,
            "immunityTurns": imm, "seenBy": list(seen_by), "speed": 5}


def _corner_map():
    """Коридор y=5 (x 0..12), на x=12 поворот вниз (y 5..15); всё остальное — стены."""
    cells = {(x, 5) for x in range(0, 13)} | {(12, y) for y in range(5, 16)}
    walls = {(x, y) for x in range(-1, 18) for y in range(-1, 18)} - cells
    return cells, walls


class EvadeTests(unittest.TestCase):
    def test_sidestep_out_of_dash_reach_around_corner(self) -> None:
        # Монетоносец шёл из-за угла в коридор, где стоит готовый к рывку враг: конец хода (11,5)
        # в 7 шагах от врага. Остаётся за углом (по шагам врага >= 12) вместо выхода в линию рывка.
        cells, walls = _corner_map()
        mem = _mem(cells, walls)
        mouse = _mouse("m", (12, 9), coins=2)
        ctx = combat.on_update({"enemy": [_enemy("e", (4, 5))]}, mem, [mouse], 10)
        path = [(12, 8), (12, 7), (12, 6), (12, 5), (11, 5)]
        out = combat.evade(ctx, mouse, (12, 9), path, 5, mem, set(), set(), cells)
        end = out[-1] if out else (12, 9)
        self.assertGreater(combat._threat_dist(ctx.threats[0], walls).get(end, 99), combat.MID_D)  # вне рывка 8+1
        self.assertLess(combat.cell_risk(ctx, end, (0, -1)), combat.cell_risk(ctx, (11, 5), (-1, 0)))

    def test_no_threat_keeps_path(self) -> None:
        cells, walls = _corner_map()
        mem = _mem(cells, walls)
        mouse = _mouse("m", (12, 9), coins=2)
        ctx = combat.on_update({"enemy": [_enemy("e", (0, 5), dcd=3)]}, mem, [mouse], 10)
        path = [(12, 10), (12, 11)]
        self.assertEqual(combat.evade(ctx, mouse, (12, 9), path, 5, mem, set(), set(), cells), path)

    def test_never_ends_on_ally_reserved_cells(self) -> None:
        # Открытое поле; враг рядом. Все клетки, которые союзники уже заняли концом хода, запрещены,
        # а клетки их путей — только как последний выбор.
        cells = {(x, y) for x in range(0, 21) for y in range(0, 21)}
        mem = _mem(cells)
        mouse = _mouse("m", (10, 10), coins=3, facing="right")
        ctx = combat.on_update({"enemy": [_enemy("e", (7, 10), facing="right")]}, mem, [mouse], 5)
        ctx.ally_cells |= {(x, 10) for x in range(11, 16)}
        reserved = {(x, y) for x in range(11, 16) for y in range(8, 13)} | {(10, 9), (10, 11)}
        out = combat.evade(ctx, mouse, (10, 10), [(11, 10)], 5, mem, set(), reserved, cells)
        end = out[-1] if out else (10, 10)
        self.assertNotIn(end, reserved)
        self.assertNotIn(end, ctx.ally_cells - set(out))
        face = (end[0] - out[-2][0], end[1] - out[-2][1]) if len(out) >= 2 else combat.brace_dir(ctx, end)
        self.assertLess(combat.cell_risk(ctx, end, face), combat.cell_risk(ctx, (11, 10), (1, 0)))
        # даже если лучшая по риску клетка занята союзником — туда не встаём
        far_cells = {c for c in cells if abs(c[0] - 10) + abs(c[1] - 10) <= 5 and c[0] >= 12}
        out2 = combat.evade(ctx, mouse, (10, 10), [(11, 10)], 5, mem, set(), reserved | far_cells, cells)
        self.assertNotIn(out2[-1] if out2 else (10, 10), reserved | far_cells)

    def test_not_into_dead_end(self) -> None:
        # Тупиковый карман дальше от врага по манхэттену проигрывает проходной клетке
        cells = {(x, 5) for x in range(0, 16)} | {(8, 4), (8, 3)}
        walls = {(x, y) for x in range(-1, 17) for y in range(2, 8)} - cells
        mem = _mem(cells, walls)
        mouse = _mouse("m", (8, 5), coins=2, facing="right")
        ctx = combat.on_update({"enemy": [_enemy("e", (3, 5))]}, mem, [mouse], 5)
        out = combat.evade(ctx, mouse, (8, 5), [], 5, mem, set(), set(), cells)
        if out:
            self.assertNotIn(out[-1], {(8, 3)})


class RetaliatorTests(unittest.TestCase):
    def _mice(self):
        return [
            _mouse("carrier", (5, 5), hp=100, coins=2),
            _mouse("weak", (6, 5), hp=50),
            _mouse("a", (7, 5), hp=90),
            _mouse("b", (8, 5), hp=100),
        ]

    def test_single_sticky_retaliator(self) -> None:
        mem = _mem({(x, 5) for x in range(20)})
        mice = self._mice()
        ctx = combat.on_update({"enemy": []}, mem, mice, 1)
        self.assertEqual(ctx.retaliator, "b")
        # b ранен до 60 (ниже порога назначения, но выше удержания) — остаётся ответчиком
        mice[3]["hp"] = 60
        ctx = combat.on_update({"enemy": []}, mem, mice, 2)
        self.assertEqual(ctx.retaliator, "b")
        # b подобрал монету — сразу снимается, новый — «a»
        mice[3]["pocket"]["coins"] = 1
        ctx = combat.on_update({"enemy": []}, mem, mice, 3)
        self.assertEqual(ctx.retaliator, "a")
        # b снова пуст и здоров — ответчик не переключается обратно
        mice[3]["pocket"]["coins"] = 0
        mice[3]["hp"] = 100
        ctx = combat.on_update({"enemy": []}, mem, mice, 4)
        self.assertEqual(ctx.retaliator, "a")

    def test_carrier_and_weak_never_retaliate_or_dash(self) -> None:
        mem = _mem({(x, 5) for x in range(20)})
        mice = [_mouse("carrier", (5, 5), coins=1), _mouse("weak", (6, 5), hp=50)]
        ctx = combat.on_update({"enemy": []}, mem, mice, 1)
        self.assertIsNone(ctx.retaliator)
        en = _enemy("e", (9, 5), facing="right", hp=10)
        for m in mice:
            self.assertFalse(combat.dash_ok(ctx, m, en, 50, (8, 5)))

    def test_favourable_only_attack(self) -> None:
        mem = _mem({(x, 5) for x in range(30)})
        ret = _mouse("r", (5, 5))
        other = _mouse("o", (4, 5))
        ctx = combat.on_update({"enemy": []}, mem, [ret, other], 1)
        self.assertIn(ctx.retaliator, ("o", "r"))
        rid = ctx.retaliator
        r_m = ret if rid == "r" else other
        o_m = other if rid == "r" else ret
        weak_en = _enemy("e", (9, 5), hp=40)
        full_en = _enemy("e", (9, 5), hp=100)
        cd_en = _enemy("e", (9, 5), hp=100, dcd=2)
        # не-ответчик: только добивание
        self.assertTrue(combat.dash_ok(ctx, o_m, weak_en, 50, (8, 5)))
        self.assertFalse(combat.dash_ok(ctx, o_m, full_en, 50, (8, 5)))
        # ответчик: спина/откат/добиваемость — да; размен в лоб с двумя готовыми врагами рядом — нет
        self.assertTrue(combat.dash_ok(ctx, r_m, full_en, 50, (8, 5)))
        self.assertTrue(combat.dash_ok(ctx, r_m, cd_en, 20, (8, 5)))
        crowd = combat.on_update(
            {"enemy": [_enemy("e", (9, 5)), _enemy("x", (12, 5)), _enemy("y", (13, 5))]}, mem, [ret, other], 2
        )
        self.assertFalse(combat.dash_ok(crowd, r_m, full_en, 20, (8, 5)))
        r_m["hp"] = 60
        self.assertFalse(combat.dash_ok(ctx, r_m, full_en, 20, (8, 5)))
        self.assertEqual(combat.dash_ok(ctx, r_m, full_en, 0, (8, 5)), False)  # броня


class PlannerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = config.flags_dict()

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(config.FLAGS, k, v)

    def _state(self, coins):
        cells = [[x, y] for x in range(730, 745) for y in range(780, 795)]
        return {
            "roundId": "r-c", "turnNo": 50, "cells": cells,
            "mice": [
                {**_mouse("m-1", (739, 788), coins=coins, facing="left")},
            ],
            "enemy": [_enemy("e-1", (736, 788), facing="left", seen_by=["m-1"])],
        }

    def test_carrier_does_not_dash_in_planner(self) -> None:
        config.configure("combat=1")
        cmd, _ = plan_moves_with_paths(self._state(coins=2), MapMemory())
        self.assertNotIn("target", cmd["mice"][0])

    def test_lone_healthy_mouse_strikes_back_in_planner(self) -> None:
        # Враг повернулся к нам спиной (facing left, мы справа) — удар в спину 50: ответчик бьёт
        config.configure("combat=1")
        cmd, _ = plan_moves_with_paths(self._state(coins=0), MapMemory())
        self.assertEqual(cmd["mice"][0].get("target"), "e-1")

    def test_stationary_mouse_braces_toward_threat(self) -> None:
        mem = _mem({(x, 5) for x in range(20)})
        ctx = combat.on_update({"enemy": [_enemy("e", (2, 5))]}, mem, [_mouse("m", (8, 5))], 1)
        self.assertEqual(combat.brace_dir(ctx, (8, 5)), (-1, 0))
        self.assertIsNone(combat.brace_dir(None, (8, 5)))


class LethalGuardTests(unittest.TestCase):
    """Удар этого хода смертелен: рывок со сменой клетки, иначе поворот лицом, иначе обычный ход."""

    def setUp(self) -> None:
        self._saved = config.flags_dict()
        config.configure("all=1")

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(config.FLAGS, k, v)

    def _strikes(self, mouse, enemy, walls=frozenset()):
        mem = _mem({(x, y) for x in range(20) for y in range(20)}, walls)
        ctx = combat.on_update({"enemy": [enemy]}, mem, [mouse], 5)
        return combat.lethal_strikes(ctx, mouse, tuple(mouse["position"]))

    def test_lethal_strike_geometry(self) -> None:
        m = _mouse("m", (10, 5), hp=50, facing="right")
        self.assertEqual(self._strikes(m, _enemy("e", (5, 5), facing="right")), [(1, 0)])  # в спину, 50
        self.assertEqual(self._strikes(m, _enemy("e", (5, 5), facing="left")), [])  # мы у него за спиной
        self.assertEqual(self._strikes(m, _enemy("e", (5, 5), facing="right", dcd=1)), [])  # откат
        self.assertEqual(self._strikes(m, _enemy("e", (0, 5), facing="right")), [])  # 9 шагов до остановки
        self.assertEqual(self._strikes(m, _enemy("e", (1, 5), facing="right")), [(1, 0)])  # ровно 8
        self.assertEqual(self._strikes(m, _enemy("e", (5, 5), facing="right"), {(7, 5)}), [])  # не видит за стеной
        self.assertEqual(self._strikes({**m, "hp": 60}, _enemy("e", (5, 5))), [])  # не смертельно
        self.assertEqual(self._strikes({**m, "immunityTurns": 1}, _enemy("e", (5, 5))), [])
        self.assertEqual(self._strikes(_mouse("m", (10, 5), hp=50, facing="right", armor=1), _enemy("e", (5, 5))), [])

    def test_guard_turn_faces_the_strike_only_if_it_saves(self) -> None:
        m = _mouse("m", (10, 5), hp=30, facing="right")
        self.assertEqual(combat.guard_turn(m, [(1, 0)]), (-1, 0))
        self.assertIsNone(combat.guard_turn({**m, "hp": 20}, [(1, 0)]))
        self.assertIsNone(combat.guard_turn(m, [(1, 0), (0, 1)]))  # с двух сторон: один из ударов всё равно 30

    def _cmd(self, mouse, enemy):
        others = [_mouse(f"z-{i}", (726 + i, 781)) for i in range(4)]  # отряд > 3: без отзыва
        state = {"roundId": "r-g", "turnNo": 50, "mice": [mouse, *others], "enemy": [enemy],
                 "cells": [[x, y] for x in range(725, 750) for y in range(780, 795)]}
        cmd, _ = plan_moves_with_paths(state, MapMemory())
        return next(c for c in cmd["mice"] if c["id"] == "m-1")

    def test_planner_dashes_away_even_when_weak_carrier(self) -> None:
        mouse = _mouse("m-1", (739, 788), hp=20, coins=2, facing="left")
        enemy = _enemy("e-1", (734, 788), facing="right", seen_by=["m-1"])
        c = self._cmd(mouse, enemy)
        self.assertEqual(c.get("target"), "e-1")
        self.assertGreater(len(c["path"]), 1)  # клетка сменилась: удар по старой клетке — промах
        config.configure("lethal_guard=0")
        self.assertNotIn("target", self._cmd(mouse, enemy))

    def test_planner_turns_to_face_when_no_dash(self) -> None:
        mouse = {**_mouse("m-1", (739, 788), hp=50, facing="right"), "dashCooldown": 2}
        enemy = _enemy("e-1", (734, 788), facing="right")
        c = self._cmd(mouse, enemy)
        self.assertEqual(c, {"id": "m-1", "facing": "left"})

    def test_planner_adjacent_enemy_turns_not_inplace_dash(self) -> None:
        # Цель вплотную: рывок без смены клетки не уводит от удара. Враг бьёт в лоб 20 при hp 20 — поворот
        # тоже не спасает, значит обычный ход, а не размен.
        mouse = _mouse("m-1", (739, 788), hp=20, facing="left")
        enemy = _enemy("e-1", (738, 788), facing="right", seen_by=["m-1"])
        self.assertNotIn("target", self._cmd(mouse, enemy))


if __name__ == "__main__":
    unittest.main()
