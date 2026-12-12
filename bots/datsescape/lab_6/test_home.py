"""Известная дорога к найденному выходу (home.py): выбор по ходам, устойчивость, порции."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import field  # noqa: E402
import hp_policy  # noqa: E402
import home  # noqa: E402
import rails  # noqa: E402
from balls import Rail  # noqa: E402
from planner import plan_moves_with_paths  # noqa: E402
from test_field import FlagCase, memory, mouse  # noqa: E402

START = (38, 100)  # до площадки прямо через туман 58 клеток


def detour(left):
    """Коридор шириной 1: от START влево до x=left, вверх и вправо к площадке (40, 40)."""
    return [(x, 100) for x in range(38, left, -1)] + [(left, y) for y in range(100, 40, -1)] + [(x, 40) for x in range(left, 41)]


def scene(left, seen=True, gap=()):
    mem = memory([])
    way = detour(left)
    mem.cells = {c for c in way if c not in gap and (seen or c not in mem.exit_cells)}
    mem.verified_safe = set(mem.cells)
    return mem, way


def run(mem, way, turns, hidden=()):
    """Мир: проходим только way, остальное — невидимые стены. Возвращает позиции по ходам."""
    pos, trail, moves = START, [START], []
    for t in range(20, 20 + turns):
        m = mouse("m", pos, coins=5)
        pay, _ = plan_moves_with_paths(
            {"roundId": "r-f", "turnNo": t, "size": [81, 121], "mice": [m], "moves": moves, "evacuationCells": [list(c) for c in sorted(mem.exit_cells)]}, mem)
        path = (pay.get("mice") or [{}])[0].get("path") or []
        steps = 0
        for c in path:
            if tuple(c) not in way and tuple(c) not in mem.exit_cells:
                break
            pos, steps = tuple(c), steps + 1
        moves = [{"mouseId": "m", "steps": steps, "position": list(pos), **({"reason": "wall"} if steps < len(path) else {})}]
        trail.append(pos)
        if pos in mem.exit_cells:
            break
    return trail


class HomeTests(FlagCase):
    def test_known_way_longer_than_optimistic_fog_is_taken_and_kept(self):
        mem, way = scene(10)  # дорога 119 клеток (~24 хода) против 58 клеток тумана (~52 хода)
        trail = run(mem, set(way), 40)
        self.assertIn(trail[-1], mem.exit_cells)
        done = [way.index(p) for p in trail if p in way]
        self.assertEqual(done, sorted(done))  # ни шагу назад
        self.assertGreater(field.get(mem).val(START), 0)

    def test_without_the_module_the_mouse_prefers_fog(self):
        # Дорога из непройденных клеток: 129 x UNV против 58 x FOG
        mem, way = scene(5)
        mem.verified_safe = set()
        fld = field.on_update({"size": (81, 121), "mice": [mouse("m", START)]}, mem, 1, None, 10 ** 7)
        self.assertNotIn(fld.cell(fld.next(fld.idx(START))), way)  # D зовёт прямо в туман

    def test_gap_torn_by_teleport_is_bridged_but_a_long_one_is_not(self):
        for n, ok in ((20, True), (home.GAP + 5, False)):
            mem, way = scene(10, gap=set(detour(10)[40:40 + n]))
            for c in set(way):  # обойти разрыв стороной нельзя
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = (c[0] + d[0], c[1] + d[1])
                    if nb not in way and nb not in mem.exit_cells:
                        mem.walls.add(nb)
            h = self._built(mem, START)
            self.assertEqual(h.view.at(START) < field.INF, ok, n)

    def _built(self, mem, pos, turns=200):
        m = mouse("m", pos, coins=5)
        for t in range(1, turns):
            field.on_update({"size": (81, 121), "mice": [m]}, mem, t, None, 10 ** 7)
            home.on_update(mem, t, {"m": pos})
            if mem.home.view is not None:
                return mem.home
        self.fail("H не построено")

    def test_same_way_by_both_fields_is_the_known_way(self):
        mem, _ = scene(10)  # 119 x VER дешевле 58 x FOG: D само ведёт по дороге, оценки равны
        self._built(mem, START)
        fld = field.get(mem)
        self.assertTrue(fld.known[fld.next(fld.idx(START))])
        self.assertEqual(home.choose(mem, {"m": mouse("m", START, coins=5)}, {"m": START}, {}), {"m"})

    def test_choice_is_by_turns_with_hysteresis(self):
        mem, _ = scene(5)
        mem.verified_safe = set()  # 129 x UNV против 58 x FOG: D ведёт через туман
        h = self._built(mem, START)
        m = {"m": mouse("m", START, coins=5)}
        for pace, was, want in ((0.9, False, True), (0.2, False, False), (0.37, False, False), (0.37, True, True)):
            h.pace, h.on = pace, {"m"} if was else set()
            self.assertEqual(home.choose(mem, m, {"m": START}, {}), {"m"} if want else set(), (pace, was))

    def test_rebuilt_field_takes_mice_off_the_known_way(self):
        # Без size площадка растёт по мере осмотра, и основное поле создаётся заново: H ещё нет, режима тоже
        mem, _ = scene(10)
        h = self._built(mem, START)
        h.pace = 0.9
        self.assertEqual(home.choose(mem, {"m": mouse("m", START, coins=5)}, {"m": START}, {}), {"m"})
        field.on_update({"size": (91, 121), "mice": []}, mem, 300, None, 10 ** 7)
        pops = home.POPS
        home.POPS = 1
        try:
            home.on_update(mem, 300, {"m": START})
        finally:
            home.POPS = pops
        self.assertIsNone(h.view)
        self.assertFalse(home.is_on(mem, "m"))

    def test_nothing_changes_until_the_exit_is_seen(self):
        mem, _ = scene(10, seen=False)
        field.on_update({"size": (81, 121), "mice": []}, mem, 1, None, 10 ** 7)
        home.on_update(mem, 1, {"m": START})
        self.assertIsNone(mem.home.job)
        self.assertIs(home.field_for(mem, "m"), field.get(mem))

    def test_pace_is_measured_on_the_mouse_that_found_the_exit(self):
        mem, _ = scene(10, seen=False)
        upd = lambda t, p: (field.on_update({"size": (321, 321), "mice": []}, mem, t, None, 10), home.on_update(mem, t, {"m": p, "far": (300, 300)}))
        mem.exit_pos, mem.exit_cells = (160, 160), {(160 + a, 160 + b) for a in range(-2, 3) for b in range(-2, 3)}
        upd(1, (10, 10))
        mem.cells.add((160, 160))
        upd(181, (155, 155))
        self.assertAlmostEqual(mem.home.pace, 180 / 290)

    def test_deadly_rail_nearby_hands_over_until_healed(self):
        mem, way = scene(10)
        h = self._built(mem, START)
        h.pace = 0.9
        pos, weak = {"m": START}, {"m": mouse("m", START, hp=50)}
        self.assertEqual(home.choose(mem, weak, pos, {"m": {way[60]}}), {"m"})       # рельса далеко: идём
        self.assertEqual(home.choose(mem, weak, pos, {"m": {way[10]}}), set())        # рядом: обычная навигация
        self.assertEqual(home.choose(mem, weak, pos, {"m": {way[60]}}), set())        # и не качаемся обратно
        self.assertEqual(home.choose(mem, weak, pos, {"m": set()}), {"m"})

    def test_cheese_detour_is_measured_along_the_known_way(self):
        # Сыр в 20 клетках к центру по прямой: через туман он «по дороге», а от известной дороги крюк 40 клеток
        mem, way = scene(10)
        stub = [(38, y) for y in range(99, 79, -1)]
        mem.cells |= set(stub)
        mem.verified_safe = set(mem.cells)
        mem.cheese = {stub[-1]: 1}
        h = self._built(mem, START)
        h.pace, m = 0.9, mouse("m", START, coins=5)
        self.assertEqual(home.choose(mem, {"m": m}, {"m": START}, {}), {"m"})
        ways = lambda f: hp_policy.cheese_ways([m], mem, f, lambda mid: set(), set(), {}, set(), 30)
        self.assertEqual(ways(lambda mid: home.field_for(mem, mid)), {})
        self.assertIn("m", ways(lambda mid: field.get(mem)))
        self.assertGreater(home.turns(mem, m), 20)

    def test_known_way_is_counted_along_known_cells(self):
        # На углу туман рядом с дорогой равен ей по D: дорогу в 118 клеток считали на 28 клеток туманом (43 хода)
        mem, _ = scene(10)
        h = self._built(mem, START)
        turns, _ = home._turns(h.view, h.view.idx(START), 5, 0.9, set())
        self.assertLess(turns, 25)

    def test_passage_survives_a_change_of_field(self):
        # Проход начат на известной дороге (D там больше), а мышь уже идёт через туман: цель ещё не достигнута
        mem, way = scene(10)
        mem.cells |= {(38, y) for y in range(99, 89, -1)}
        self._built(mem, START)
        rail = Rail(frozenset({(38, 96)}), dist={(38, 96): 0})
        rails.on_update(mem, {"m": START}, [rail], 30)
        mem.rail_state.active["m"] = (field.get(mem).at(START) + 500, 50, True, START)
        got = rails.crossing(mouse("m", START), mem, 30, set(), set())
        self.assertIsNotNone(got)
        self.assertEqual(mem.rail_state.active["m"], (field.get(mem).at(START), 50, False, START))


if __name__ == "__main__":
    unittest.main()
