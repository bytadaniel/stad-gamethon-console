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


class DeadlineTests(unittest.TestCase):
    """Уклонение ограничено сроком: коридор шириной 2 (y 5..6), выход справа, враг впереди."""

    CELLS = {(x, y) for x in range(0, 81) for y in (5, 6)}
    WALLS = {(x, y) for x in range(-1, 82) for y in (4, 7)} | {(x, y) for x in (-1, 81) for y in (5, 6)}
    NAMES = {v: k for k, v in combat.DIRS.items()}

    def _run(self, enemy_at, turns, hp=100, coins=0, start=(20, 5)):
        """Мышь каждый ход хочет на 5 клеток вправо; enemy_at(ход, клетка мыши) -> враг | None (не виден)."""
        mem = _mem(self.CELLS, self.WALLS)
        mem.exit_pos = (80, 5)
        pos, face, trail = start, "right", [start]
        for turn in range(1, turns + 1):
            mouse = _mouse("m", pos, hp=hp, coins=coins, facing=face)
            en = enemy_at(turn, pos)
            ctx = combat.on_update({"enemy": [en] if en else []}, mem, [mouse], turn)
            taken = {tuple(en["position"])} if en else set()
            path = [(x, pos[1]) for x in range(pos[0] + 1, min(80, pos[0] + 5) + 1)]
            while path and path[-1] in taken:
                path.pop()
            path = combat.evade(ctx, mouse, pos, path, 5, mem, taken, taken, self.CELLS)
            if path:
                prev = path[-2] if len(path) > 1 else pos
                pos = path[-1]
                face = self.NAMES[(pos[0] - prev[0], pos[1] - prev[1])]
            trail.append(pos)
        return trail

    def test_still_enemy_in_corridor_is_passed(self) -> None:
        for hp, coins in ((100, 0), (100, 5), (50, 5), (20, 4)):
            with self.subTest(hp=hp, coins=coins):
                trail = self._run(lambda t, p: _enemy("e", (28, 5), facing="left"), 40, hp, coins)
                self.assertGreater(trail[-1][0], 45)

    def test_back_and_forth_at_view_edge_ends(self) -> None:
        # Подошли — враг виден, уклонились назад — пропал, вернулись — снова виден (6090ed2d, ходы 79-746)
        path = [(x, 5) for x in range(28, 33)]
        for jitter in (0, 1):  # 1: враг топчется и меняет id — спокойным не станет, но срок у мыши один
            for hp, limit in ((100, 8), (25, 24)):
                with self.subTest(jitter=jitter, hp=hp):
                    mem = _mem(self.CELLS, self.WALLS)
                    mem.exit_pos = (80, 5)
                    evaded = []
                    for turn in range(1, 4 * limit, 2):
                        near, back = (_mouse("m", (x, 5), hp=hp, coins=4, facing="right") for x in (27, 21))
                        en = _enemy(f"e{jitter * (turn // 10)}", (28, 5 + jitter * (turn // 2 % 2)), facing="left")
                        ctx = combat.on_update({"enemy": [en]}, mem, [near], turn)
                        evaded.append(combat.evade(ctx, near, (27, 5), path, 5, mem, set(), set(), self.CELLS) != path)
                        ctx = combat.on_update({"enemy": []}, mem, [back], turn + 1)
                        combat.evade(ctx, back, (21, 5), [], 5, mem, set(), set(), self.CELLS)
                    self.assertTrue(all(evaded[:3]))  # сначала уклоняемся
                    self.assertLessEqual(sum(evaded), limit)
                    self.assertFalse(any(evaded[limit:]))

    def test_attacking_enemy_is_still_evaded(self) -> None:
        # Враг наседает (каждый второй ход ближе): носильщик не идёт мимо, пока не вышел срок, а мышь,
        # которую убьёт один удар, держится дольше; после срока идёт и она
        for hp, held in ((100, 8), (20, 24)):
            with self.subTest(hp=hp):
                trail = self._run(lambda t, p: _enemy("e", (28, 5 + t % 2), facing="left"), 60, hp, 5)
                self.assertLess(max(x for x, _ in trail[:held]), 28)
                self.assertGreater(trail[-1][0], 45)

    def test_fresh_hit_makes_still_enemy_a_threat_again(self) -> None:
        mem = _mem(self.CELLS, self.WALLS)
        mouse = _mouse("m", (20, 5), coins=2)
        for turn in range(1, 20):
            ctx = combat.on_update({"enemy": [_enemy("e", (24, 5))]}, mem, [mouse], turn)
        self.assertEqual(combat.cell_risk(ctx, (20, 5), (1, 0)), 0.0)
        combat.on_update({"enemy": [_enemy("e", (24, 5), dcd=3)]}, mem, [mouse], 20)
        ctx = combat.on_update({"enemy": [_enemy("e", (24, 5), dcd=0)]}, mem, [mouse], 23)
        self.assertGreater(combat.cell_risk(ctx, (20, 5), (1, 0)), 0.0)

    def test_planner_penalty_cells_expire_too(self) -> None:
        # Штраф планировщика за клетки перед врагом уводит мышь назад без evade — эти ходы тоже в счёт
        mem = _mem(self.CELLS, self.WALLS)
        mem.exit_pos = (80, 5)
        mouse = _mouse("m", (20, 5), hp=25, coins=4, facing="right")
        on = []
        for turn in range(1, 60):  # враг топчется, спокойным не станет
            en = _enemy("e", (24, 5 + turn // 2 % 2), facing="left")
            ctx = combat.on_update({"enemy": [en]}, mem, [mouse], turn)
            on.append(bool(combat.threat_cells(ctx, mouse)))
            combat.evade(ctx, mouse, (20, 5), [(19, 5), (18, 5)], 5, mem, set(), set(), self.CELLS)
        self.assertTrue(all(on[:10]))
        self.assertFalse(any(on[50:]))
        calm = combat.on_update({"enemy": [_enemy("c", (24, 5), facing="left")]}, mem, [mouse], 100)
        self.assertIn((21, 5), combat.threat_cells(calm, _mouse("n", (20, 5))))
        calm = combat.on_update({"enemy": [_enemy("c", (24, 5), facing="left")]}, mem, [mouse], 120)
        self.assertEqual(combat.threat_cells(calm, _mouse("n", (20, 5))), set())

    def _blocked(self, cells, stops=(), coins=2, hp=50):
        mem = _mem(cells, {(x, y) for x in range(-1, 40) for y in range(3, 9)} - cells)
        mem.exit_pos = (80, 5)
        mouse = _mouse("m", (20, 5), hp=hp, coins=coins, facing="right")
        en = _enemy("e", (21, 5), facing="left")
        for turn in range(1, 20):  # давно стоит
            ctx = combat.on_update({"enemy": [en]}, mem, [mouse], turn)
        out = combat.evade(ctx, mouse, (20, 5), [], 5, mem, {(21, 5)}, {(21, 5), *stops}, cells, wanted=[(21, 5)])
        return ctx, mouse, en, out

    def test_enemy_on_wanted_cell_is_bypassed(self) -> None:
        wide = {(x, y) for x in range(0, 31) for y in (5, 6)}
        narrow = {(x, 5) for x in range(0, 31)}
        for cells in (wide, narrow):  # в узком — сквозь врага: сталкивают только конечные клетки
            out = self._blocked(cells)[3]
            self.assertGreater(out[-1][0], 21)

    def test_closed_passage_is_struck_only_when_affordable(self) -> None:
        narrow = {(x, 5) for x in range(0, 31)}
        stops = [(x, 5) for x in range(22, 31)]
        for hp, strike in ((100, True), (50, False)):
            ctx, mouse, en, out = self._blocked(narrow, stops, hp=hp)
            self.assertEqual(out, [])
            self.assertEqual(combat.dash_ok(ctx, mouse, en, 20, (20, 5)), strike)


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


if __name__ == "__main__":
    unittest.main()
