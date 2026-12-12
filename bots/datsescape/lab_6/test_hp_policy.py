from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config  # noqa: E402
import field  # noqa: E402
import hp_policy  # noqa: E402
from planner import LEGACY_COSTS, MapMemory, PathCosts, plan_moves_with_paths  # noqa: E402


def _mouse(hp: int, cheese: int = 0, cap: int = 0, mid: str = "m-1", pos=(5, 5)) -> dict:
    return {
        "id": mid,
        "position": list(pos),
        "facing": "down",
        "speed": 5,
        "hp": hp,
        "pocket": {"coins": 0, "cheese": cheese},
        "equipment": {"boots": 0, "belt": 0, "armor": 0, "cap": cap},
    }


class FlagsMixin:
    def setUp(self) -> None:  # noqa: D401
        self._saved = config.flags_dict()

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(config.FLAGS, k, v)


class HealCommandTests(unittest.TestCase):
    def heal(self, hp: int, cheese: int, enemies: bool = False):
        return hp_policy.heal_command(_mouse(hp, cheese), enemies)

    def test_critical_heals_exact_amount(self) -> None:
        self.assertEqual(self.heal(50, 2), {"id": "m-1", "heal": 1})
        self.assertEqual(self.heal(26, 2), {"id": "m-1", "heal": 1})
        self.assertEqual(self.heal(25, 2), {"id": "m-1", "heal": 2})
        self.assertEqual(self.heal(5, 4), {"id": "m-1", "heal": 2})
        self.assertEqual(self.heal(25, 1), {"id": "m-1", "heal": 1})

    def test_never_heals_full_or_without_cheese(self) -> None:
        self.assertIs(self.heal(100, 2), False)
        self.assertIs(self.heal(100, 2, enemies=True), False)
        self.assertIs(self.heal(30, 0), False)
        self.assertIs(self.heal(90, 2), False)

    def test_wounded_band(self) -> None:
        # одна штука сыра при 75/70 бережётся под люк
        self.assertIs(self.heal(75, 1), False)
        self.assertIs(self.heal(70, 1), False)
        # дёшево (потеря <= 10 HP)
        self.assertEqual(self.heal(60, 1), {"id": "m-1", "heal": 1})
        # запас сыра или враги рядом
        self.assertEqual(self.heal(75, 2), {"id": "m-1", "heal": 1})
        self.assertEqual(self.heal(75, 1, enemies=True), {"id": "m-1", "heal": 1})
        self.assertIs(self.heal(76, 2), False)


class AdjustCostsTests(unittest.TestCase):
    def costs_for(self, **kw) -> PathCosts:
        c = PathCosts()
        hp_policy.adjust_costs(c, _mouse(**kw))
        return c

    def test_full_hp_untouched(self) -> None:
        self.assertEqual(self.costs_for(hp=100), LEGACY_COSTS)
        self.assertEqual(self.costs_for(hp=80), LEGACY_COSTS)
        self.assertEqual(self.costs_for(hp=60, cap=1), LEGACY_COSTS)

    def test_wounded_moderate(self) -> None:
        c = self.costs_for(hp=70, cheese=1)
        self.assertGreater(c.fog, LEGACY_COSTS.fog)
        self.assertLess(c.fog, 3.0)
        self.assertGreater(c.known / c.safe, LEGACY_COSTS.known / LEGACY_COSTS.safe)
        self.assertFalse(c.forbid_fog)

    def test_critical_retreat(self) -> None:
        c = self.costs_for(hp=50)
        self.assertTrue(c.forbid_fog)
        self.assertGreaterEqual(c.fog, hp_policy.CRITICAL_FOG_MIN)
        self.assertTrue(hp_policy.is_retreat(_mouse(50)))
        self.assertFalse(hp_policy.is_retreat(_mouse(50, cheese=1)))
        self.assertFalse(hp_policy.is_retreat(_mouse(50, cap=1)))
        self.assertFalse(hp_policy.is_retreat(_mouse(51)))
        # под шапкой — только умеренно
        self.assertFalse(self.costs_for(hp=40, cap=1).forbid_fog)

    def test_multiplies_previous_costs(self) -> None:
        c = PathCosts(fog=2.0, known=1.2)  # как будто пакет C уже поднял
        hp_policy.adjust_costs(c, _mouse(70))
        self.assertAlmostEqual(c.fog, 2.0 * hp_policy.WOUNDED_FOG_MULT)
        self.assertAlmostEqual(c.known, 1.2 * hp_policy.WOUNDED_KNOWN_MULT)
        c = PathCosts(fog=100.0)
        hp_policy.adjust_costs(c, _mouse(40))
        self.assertGreaterEqual(c.fog, 100.0)


class PenaltyTests(unittest.TestCase):
    def test_unverified_penalised_only_when_critical(self) -> None:
        mem = MapMemory()
        mem.cells = {(0, 0), (1, 0), (2, 0)}
        mem.verified_safe = {(0, 0)}
        pens: dict = {(2, 0): 1.0}
        hp_policy.adjust_penalties(pens, _mouse(40), mem)
        self.assertNotIn((0, 0), pens)
        self.assertAlmostEqual(pens[(1, 0)], hp_policy.UNVERIFIED_PENALTY)
        self.assertAlmostEqual(pens[(2, 0)], 1.0 + hp_policy.UNVERIFIED_PENALTY)
        for m in (_mouse(60), _mouse(40, cap=1)):
            pens = {}
            hp_policy.adjust_penalties(pens, m, mem)
            self.assertEqual(pens, {})


class RetreatPlanningTests(FlagsMixin, unittest.TestCase):
    """Карта 20x20 (выход (10,10)); известен только обходной коридор, прямой путь — туман."""

    def test_retreat_waits_when_no_known_progress(self) -> None:
        config.configure("all=0,hp_policy=1")
        st = {"roundId": "r-w", "turnNo": 40, "mapSize": [20, 20],
              "cells": [[5, 5], [5, 4], [5, 3]], "mice": [_mouse(30)]}
        cmd, _ = plan_moves_with_paths(st, MapMemory())
        self.assertNotIn("path", cmd["mice"][0])

    def test_retreat_released_after_standing_still(self) -> None:
        # Живой test-13: после рестарта (пустая память) мышь в RETREAT стояла вечно.
        config.configure("all=0,hp_policy=1")
        mem = MapMemory()
        moved = False
        for turn in range(40, 40 + hp_policy.RETREAT_STUCK_RELEASE + 3):
            st = {"roundId": "r-w", "turnNo": turn, "mapSize": [20, 20],
                  "cells": [[5, 5], [5, 4], [5, 3]], "mice": [_mouse(30)]}
            cmd, _ = plan_moves_with_paths(st, mem)
            if "path" in cmd["mice"][0]:
                moved = True
                break
        self.assertTrue(moved)

    def state(self, hp: int, cheese: int = 0) -> dict:
        # (5,5) -> влево до (2,5) -> вниз до (2,10) -> вправо до (8,10); прямо вниз — туман
        cells = [[x, 5] for x in range(2, 6)] + [[2, y] for y in range(5, 11)] + [[x, 10] for x in range(2, 9)]
        return {
            "roundId": "r-hp",
            "turnNo": 40,
            "mapSize": [20, 20],
            "cells": cells,
            "mice": [_mouse(hp, cheese)],
        }

    def plan(self, spec: str, hp: int, cheese: int = 0):
        config.configure(spec)
        st = self.state(hp, cheese)
        known = {tuple(c) for c in st["cells"]}
        cmd, _ = plan_moves_with_paths(st, MapMemory())
        return cmd["mice"][0], known

    def test_retreat_never_steps_into_fog(self) -> None:
        cmd, known = self.plan("all=0,hp_policy=1", hp=40)
        self.assertNotIn("heal", cmd)
        self.assertTrue(cmd.get("path"), cmd)  # идёт к выходу по известным клеткам, а не стоит
        for cell in cmd.get("path") or []:
            self.assertIn(tuple(cell), known)

    def test_legacy_would_step_into_fog(self) -> None:
        cmd, known = self.plan("all=0", hp=40)
        self.assertTrue(any(tuple(c) not in known for c in cmd.get("path") or []))

    def test_critical_with_cheese_heals_first(self) -> None:
        cmd, _ = self.plan("all=0,hp_policy=1", hp=20, cheese=2)
        self.assertEqual(cmd, {"id": "m-1", "heal": 2})

    def test_full_hp_same_as_legacy(self) -> None:
        a, _ = self.plan("all=0", hp=100)
        b, _ = self.plan("all=0,hp_policy=1", hp=100)
        self.assertEqual(a, b)


class UnverifiedBudgetTests(FlagsMixin, unittest.TestCase):
    """Бюджет непроверенных клеток за ход: режем только тем, кого люк убьёт (замеры в hp_policy)."""

    def test_budget_table(self) -> None:
        ub = hp_policy.unverified_budget
        self.assertIsNone(ub(_mouse(100), 0.5, True, 0))
        self.assertIsNone(ub(_mouse(50, cap=1), 0.5, True, 0))
        self.assertIsNone(ub(_mouse(50, cheese=1), 0.5, True, 0))
        lethal = _mouse(50)
        self.assertEqual(ub(lethal, 0.9, True, 0), 3)  # снаружи: 0.02 / 0.0065
        self.assertEqual(ub(lethal, 0.5, True, 0), 1)  # глубже: 0.02 / 0.015
        carrier = dict(_mouse(50), pocket={"coins": 2, "cheese": 0})
        self.assertEqual(ub(carrier, 0.9, True, 0), 0)  # есть кому проверять — ждём слой
        self.assertEqual(ub(carrier, 0.9, True, hp_policy.RETREAT_STUCK_RELEASE), 1)
        self.assertEqual(ub(carrier, 0.9, False, 0), 1)  # некому — сам, медленно
        self.assertIsNone(ub(carrier, 0.9, True, 0, out_of_time=True))
        # не назначенный разведчик (SOLO) при живом разведчике — тоже ждёт слой
        self.assertEqual(ub(lethal, 0.9, True, 0, explorer=False), 0)
        self.assertEqual(ub(lethal, 0.9, False, 0, explorer=False), 3)

    def test_trim_unverified(self) -> None:
        safe = {(0, 0), (1, 0), (3, 0)}
        path = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
        self.assertEqual(hp_policy.trim_unverified(path, safe, None), path)
        self.assertEqual(hp_policy.trim_unverified(path, safe, 0), [(1, 0)])
        self.assertEqual(hp_policy.trim_unverified(path, safe, 1), [(1, 0), (2, 0), (3, 0)])
        self.assertEqual(hp_policy.trim_unverified(path, safe, 3), path)

    def test_planner_lethal_explorer_capped_healthy_not(self) -> None:
        config.configure("all=1")
        for hp, x, cap in ((50, 20, 3), (50, 200, 1), (100, 20, 5)):
            mem = MapMemory()
            st = {"roundId": f"r-ub-{hp}-{x}", "turnNo": 50, "size": [911, 911],
                  "cells": [[xx, 455] for xx in range(x - 10, x + 40)] + [[x + 300, 455]],
                  # напарник с полным карманом (иначе одинокую мышь hp 50 отзывают) эвакуируется:
                  # m-1 — запасной разведчик, единственный, кто проверяет клетки
                  "mice": [_mouse(hp, pos=(x, 455)), dict(_mouse(100, mid="m-2", pos=(x + 300, 455)),
                                                         pocket={"coins": 5, "cheese": 0})]}
            _, paths = plan_moves_with_paths(st, mem)
            self.assertEqual(len(paths["m-1"]) - 1, cap, (hp, x))


class CheeseWaysTests(FlagsMixin, unittest.TestCase):
    """Поход за сыром: чистый крюк (путь + D сыра - D мыши) сравниваем с ценой лишнего люка."""

    def ways(self, mice, cheese, fog=(), skip=(), safe=None, avoid=(), penalties=None, shut=(), exits=None, turn=1):
        # Коридор x = 0..299, y = 5; выход справа (400, 5): D падает слева направо
        mem = MapMemory()
        mem.round_id = "r-ch"
        mem.exit_pos, mem.exit_cells = (400, 5), {(400, 5)}
        if exits:
            mem.exit_pos, mem.exit_cells = min(exits), set(exits)
        mem.cells = {(x, 5) for x in range(1, 300)} - set(fog)
        mem.walls = {(x, y) for x in range(300) for y in (4, 6)}
        mem.verified_safe = set(mem.cells) if safe is None else set(safe)
        mem.cheese = {c: 1 for c in cheese}
        field.on_update({"size": (420, 20), "mice": mice}, mem, 1, None, 10 ** 7)
        return hp_policy.cheese_ways(
            mice, mem, lambda mid: field.get(mem), lambda mid: set(shut), set(avoid), penalties or {}, set(skip), turn)

    def test_detour_back_is_paid_twice(self) -> None:
        hurt, far = _mouse(50, pos=(100, 5)), hp_policy.CHEESE_WORTH_LETHAL // 2
        self.assertEqual(self.ways([hurt], [(90, 5)])["m-1"][-1], (90, 5))
        self.assertEqual(len(self.ways([hurt], [(90, 5)])["m-1"]), 10)
        self.assertEqual(self.ways([hurt], [(100 - far - 2, 5)]), {})

    def test_cheese_on_the_way_is_almost_free(self) -> None:
        self.assertEqual(self.ways([_mouse(50, pos=(100, 5))], [(180, 5)])["m-1"][-1], (180, 5))

    def test_healthy_goes_only_near_and_full_pocket_stays(self) -> None:
        back = (100 - hp_policy.CHEESE_WORTH // 2 - 2, 5)
        self.assertEqual(self.ways([_mouse(100, pos=(100, 5))], [back]), {})
        self.assertIn("m-1", self.ways([_mouse(50, pos=(100, 5))], [back]))
        self.assertIn("m-1", self.ways([_mouse(100, pos=(100, 5))], [(97, 5)]))
        self.assertEqual(self.ways([_mouse(100, cheese=2, pos=(100, 5))], [(99, 5)]), {})

    def test_lethal_near_the_exit_still_goes_for_cheese(self) -> None:
        # r20261212-150438, lab_3-3 6cd77691: D = 14, сыр в 5-10 шагах, предел был D / 4 — не пошла и погибла
        hurt = _mouse(30, pos=(290, 5))
        hurt["pocket"]["coins"] = 7
        door = {"exits": {(301, 5)}}
        self.assertEqual(self.ways([hurt], [(280, 5)], safe=[(290, 5)], **door)["m-1"][-1], (280, 5))
        # площадка в двух ходах по проверенным клеткам — к ней; не проверены или дальше — за сыром
        verified = {(x, 5) for x in range(270, 300)}
        hurt["position"] = [294, 5]
        self.assertEqual(self.ways([hurt], [(288, 5)], safe=verified, exits={(299, 5)}), {})
        hurt["position"] = [285, 5]
        self.assertIn("m-1", self.ways([hurt], [(280, 5)], safe=verified, exits={(299, 5)}))
        # здоровой предел по D остаётся, а когда ходов нет — не идёт никто
        self.assertEqual(self.ways([_mouse(80, pos=(290, 5))], [(280, 5)], **door), {})
        self.assertEqual(self.ways([hurt], [(280, 5)], turn=884, **door), {})

    def test_one_cheese_for_one_mouse_wounded_first(self) -> None:
        mice = [_mouse(100, mid="ok", pos=(99, 5)), _mouse(50, mid="hurt", pos=(102, 5))]
        self.assertEqual(list(self.ways(mice, [(98, 5)])), ["hurt"])
        self.assertEqual(set(self.ways(mice, [(98, 5), (97, 5)])), {"ok", "hurt"})

    def test_unverified_cells_cost_risk(self) -> None:
        hurt = [_mouse(50, pos=(100, 5))]
        self.assertIn("m-1", self.ways(hurt, [(70, 5)]))
        self.assertEqual(self.ways(hurt, [(70, 5)], safe=[(100, 5)]), {})

    def test_never_through_fog_trap_rail_and_not_when_late(self) -> None:
        hurt = [_mouse(50, pos=(100, 5))]
        for kw in ({"fog": [(95, 5)]}, {"avoid": [(95, 5)]}, {"shut": [(95, 5)]}, {"skip": ["m-1"]}):
            self.assertEqual(self.ways(hurt, [(90, 5)], **kw), {}, kw)

    def test_planner_sends_wounded_carrier_back_for_cheese(self) -> None:
        config.configure("all=1")
        # Несёт монеты, выход справа, сыр в 14 клетках сзади: радиус лута ведомого (10) его не видит
        carrier = dict(_mouse(50, pos=(200, 455)), pocket={"coins": 5, "cheese": 0})
        mate = _mouse(100, mid="m-2", cheese=2, pos=(230, 455))
        mem = MapMemory()
        cells = [[x, 455] for x in range(170, 260)]
        for turn, x in ((50, 200), (51, 195), (52, 190)):  # ход за ходом цель не меняется
            carrier["position"] = [x, 455]
            st = {"roundId": "r-chp", "turnNo": turn, "size": [911, 911], "cells": cells,
                  "cheese": [[186, 455]], "mice": [carrier, mate]}
            cmd, _ = plan_moves_with_paths(st, mem)
            way = next(c for c in cmd["mice"] if c["id"] == "m-1")["path"]
            self.assertEqual(way[-1], [max(186, x - 5), 455])

    def test_cheese_underfoot_is_not_a_goal(self) -> None:
        # Карман был полон, мышь съела оба куска, стоя на сыре: он остался под ней, а пути до него нет
        self.assertEqual(self.ways([_mouse(50, pos=(100, 5))], [(100, 5)]), {})
        self.assertEqual(self.ways([_mouse(50, pos=(100, 5))], [(100, 5), (97, 5)])["m-1"][-1], (97, 5))

    def test_known_way_out_but_no_time_for_cheese(self) -> None:
        # Дорога к выходу известна целиком (255 клеток = 51 ход), сыр в 14 клетках сзади
        config.configure("all=1")
        for turn, x in ((600, 195), (825, 205)):  # времени вдоволь — за сыром; впритык — к выходу
            mem = MapMemory()
            st = {"roundId": "r-late", "turnNo": turn, "size": [911, 911], "cells": [[q, 455] for q in range(170, 458)],
                  "walls": [[q, y] for q in range(170, 453) for y in (454, 456)], "cheese": [[186, 455]],
                  "mice": [dict(_mouse(50, pos=(200, 455)), pocket={"coins": 5, "cheese": 0})]}
            mem.round_id, mem.verified_safe = "r-late", {(q, 455) for q in range(170, 458)}
            _, paths = plan_moves_with_paths(st, mem)
            self.assertEqual(paths["m-1"][-1][0], x, turn)

    def test_wounded_explorer_passes_waiting_follower(self) -> None:
        # r20261212-122626, копия 2, ходы 870-899: край слоя занят ведомым, который ждёт этого же разведчика
        config.configure("all=1")
        mem, x = MapMemory(), 200
        mem.round_id, mem.verified_safe = "r-pass", {(q, 455) for q in range(180, 203)}
        for turn in range(50, 56):
            st = {"roundId": "r-pass", "turnNo": turn, "size": [911, 911],
                  "cells": [[q, 455] for q in range(180, 206)], "walls": [[q, y] for q in range(180, 206) for y in (454, 456)],
                  "mice": [_mouse(50, mid="a", pos=(x, 455)), dict(_mouse(50, mid="b", pos=(202, 455)), pocket={"coins": 5, "cheese": 0})]}
            _, paths = plan_moves_with_paths(st, mem)
            x = paths["a"][-1][0] if "a" in paths else x
        self.assertGreater(x, 202)


if __name__ == "__main__":
    unittest.main()
