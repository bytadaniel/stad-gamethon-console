"""Карман без выхода (escape.py): прорыв через люк или телепорт, отзыв пустых."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import escape  # noqa: E402
import planner  # noqa: E402
from planner import plan_moves_with_paths  # noqa: E402
from test_field import FlagCase, memory, mouse, upd  # noqa: E402

# Комната x 11..16, y 11..12; проход шириной 2 в (17, 11) и (18, 12) закрыт ловушками по диагонали; за ним туман
ART = ["#" * 12, "#...........", "#...........", "#" * 12]
GATE = ((17, 11), (18, 12))


def turn(mice, kind="pit", gate=GATE, t=100, art=ART):
    mem = memory(art, exit_pos=(60, 60))
    for c in gate:
        mem.known_traps[c] = 10
        (mem.known_pits if kind == "pit" else mem.known_teleports)[c] = 10
    return plan_moves_with_paths({"roundId": "r-f", "turnNo": t, "size": [121, 121], "mice": mice, "moves": []}, mem)


class PocketTests(FlagCase):
    def test_healthy_mouse_breaks_out_through_the_hatch(self):
        # r20261212-150438, lab_2-2 8defbd95: 840 ходов за двумя люками
        for kind in ("pit", "teleport"):
            _, paths = turn([mouse("a", (14, 11), coins=3)], kind)
            self.assertIn(tuple(paths["a"][-1]), GATE, kind)

    def test_wounded_mouse_never_takes_the_hatch(self):
        for hp in (50, 25):
            pay, paths = turn([mouse("a", (14, 11), hp=hp, coins=3)])
            self.assertNotIn(tuple(paths.get("a", [(0, 0)])[-1]), GATE)
            self.assertNotIn("recall", pay)
        hurt = mouse("a", (14, 11), hp=50, coins=3)  # телепорт не ранит
        mem = memory(ART, exit_pos=(60, 60))
        upd(mem, traps=(set(), set(GATE), set()), mice=[hurt], size=(121, 121))
        self.assertIn(escape.breakout(hurt, (14, 11), mem, set(), set(GATE), set())[-1], GATE)
        self.assertEqual(escape.breakout(hurt, (14, 11), mem, set(GATE), set(), set()), [])

    def test_free_way_is_preferred_to_the_hatch(self):
        _, paths = turn([mouse("a", (14, 11), coins=3)], gate=GATE[:1])
        self.assertNotIn(GATE[0], {tuple(c) for c in paths["a"]})

    def test_fallback_search_is_shared_by_the_squad(self):
        # D = INF у всего отряда сразу: полный A* на каждую мышь давал ход в 312 мс
        orig, caps = planner._choose_inward_path, []
        planner._choose_inward_path = lambda *a, **k: caps.append(k["max_expansions"]) or []
        try:
            for n in (1, 4):
                turn([mouse(str(i), (13 + i, 11), hp=50, coins=3) for i in range(n)])
                self.assertTrue(caps)
                self.assertEqual(set(caps), {5000 // n})
                caps.clear()
        finally:
            planner._choose_inward_path = orig

    def test_empty_squad_in_a_blind_pocket_is_recalled(self):
        blind = ["#" * 8, "#......#", "#......#", "#" * 8]  # из спавна в глухой карман
        a, b = mouse("a", (12, 11), cheese=1), mouse("b", (14, 11))
        self.assertTrue(turn([a, b], gate=(), art=blind)[0].get("recall"))
        rich = mouse("b", (14, 11), coins=1)
        for mice, t in (([a, rich], 100), ([a, b, mouse("c", (15, 11))], 100), ([a, b], 850)):
            self.assertNotIn("recall", turn(mice, gate=(), art=blind, t=t)[0])


class LockedTests(FlagCase):
    """r20261212-205858, lab_5-4 a99ef1a3: HP 50, 5 монет; с двух сторон рельсы из двух клеток, за люком — пол."""
    ART = ["#" * 12, "#..........", "#.##########", "#.##########", "#...########", "#...########", "##.#########", "##.########."]
    PIT, RAIL = (11, 12), {(12, 16)}

    def setUp(self):
        super().setUp()
        self.mem = memory(self.ART, exit_pos=(60, 60))

    def ask(self, *mice, start=100, turns=escape.LOCK_TURNS, pits=True, toll=True, teleports=()):
        upd(self.mem, mice=mice, size=(121, 121))
        got = [escape.hopeless(list(mice), self.mem, t, {self.PIT} if pits else set(), set(teleports), self.RAIL if toll else set())
               for t in range(start, start + turns + 1)]
        self.assertFalse(any(got[:-1]))
        return got[-1]

    def test_locked_mouse_with_coins_is_recalled(self):
        self.assertTrue(self.ask(mouse("a", (12, 14), hp=50, coins=5)))

    def test_not_before_the_term(self):
        self.assertFalse(self.ask(mouse("a", (12, 14), hp=50, coins=5), turns=escape.LOCK_TURNS - 1))

    def test_not_when_a_new_squad_is_late(self):
        self.assertFalse(self.ask(mouse("a", (12, 14), hp=50, coins=5), start=899 - escape.FRESH_TURNS))

    def test_anyone_who_can_walk_stays(self):
        a = (12, 14)
        self.assertFalse(self.ask(mouse("a", a, hp=100, coins=5)))            # удар переживёт
        self.assertFalse(self.ask(mouse("a", a, hp=50, coins=5, cheese=1)))   # вылечится
        self.assertFalse(self.ask(mouse("a", a, hp=50, coins=5), toll=False))  # у рельсы бывает окно
        self.assertFalse(self.ask(mouse("a", a, hp=50, coins=5), teleports=[(13, 15)]))
        self.mem.cheese[(13, 15)] = 1
        self.assertFalse(self.ask(mouse("a", a, hp=50, coins=5)))
        self.mem.cheese.clear()
        self.mem.walls.discard((14, 14))  # туман: там ещё не смотрели
        self.assertFalse(self.ask(mouse("a", a, hp=50, coins=5)))

    def test_one_free_mouse_keeps_the_squad(self):
        a, free = mouse("a", (12, 14), hp=50, coins=5), mouse("b", (12, 15), hp=100)
        self.assertFalse(self.ask(a, free))
        self.assertFalse(self.ask(a, {**a, "id": "b"}, {**a, "id": "c"}))  # сервер отзывает не больше двух
        self.assertTrue(escape.hopeless([a, {**a, "id": "b"}], self.mem, 161, {self.PIT}, set(), self.RAIL))

    def test_term_restarts_when_the_way_opens(self):
        a = mouse("a", (12, 14), hp=50, coins=5)
        self.assertFalse(self.ask(a, turns=40))
        self.assertFalse(self.ask(a, start=141, turns=1, pits=False))  # люк сработал под другой мышью: проход
        self.assertFalse(self.ask(a, start=143, turns=40))


if __name__ == "__main__":
    unittest.main()
