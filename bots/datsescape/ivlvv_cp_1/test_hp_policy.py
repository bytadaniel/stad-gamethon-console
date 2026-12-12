from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
