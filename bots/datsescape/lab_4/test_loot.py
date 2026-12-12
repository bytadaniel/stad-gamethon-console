"""D: лут — мешки со скрытым содержимым, лут ведомого вне слоя, крюк за лутом."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import column  # noqa: E402
import config as bot_config  # noqa: E402
from planner import MapMemory, _trim_path_for_loot, plan_moves_with_paths  # noqa: E402

HIDDEN = {"cheese": 0, "coins": 0, "boots": 0, "belt": 0, "armor": 0, "cap": 0}


def mouse(mid, pos, hp=100, cheese=0, coins=0, cap=0, belt=0):
    return {
        "id": mid, "position": list(pos), "facing": "right", "speed": 5, "hp": hp,
        "pocket": {"coins": coins, "cheese": cheese},
        "equipment": {"boots": 0, "belt": belt, "armor": 0, "cap": cap},
    }


class FlagCase(unittest.TestCase):
    spec = "all=0,column=1"

    def setUp(self) -> None:
        self._saved = bot_config.flags_dict()
        bot_config.configure(self.spec)

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(bot_config.FLAGS, k, v)


def _mem() -> MapMemory:
    mem = MapMemory()
    mem.round_id = "r-loot"
    mem.exit_pos = (455, 455)
    return mem


class HiddenBagTests(FlagCase):
    def test_hidden_bag_has_expected_value(self) -> None:
        mem = _mem()
        mem.equipment[(3, 0)] = ("bags", {"position": [3, 0], **HIDDEN})
        self.assertTrue(column.is_hidden_bag(HIDDEN))
        self.assertFalse(column.is_hidden_bag({**HIDDEN, "coins": 2}))
        v = column.hidden_bag_value((3, 0), mouse("m", (0, 0)), mem)
        self.assertGreaterEqual(v, column.HIDDEN_BAG_COIN_VALUE)
        self.assertEqual(column.hidden_bag_value((3, 0), mouse("m", (0, 0), coins=5), mem), 0.0)  # карман полон
        self.assertGreater(column.hidden_bag_value((3, 0), mouse("m", (0, 0), coins=5, belt=1), mem), 0.0)
        # Свой выпавший мешок с известным содержимым — не «скрытый» (оценивается по содержимому)
        mem.equipment[(4, 0)] = ("bags", {"position": [4, 0], **HIDDEN, "coins": 2})
        self.assertEqual(column.hidden_bag_value((4, 0), mouse("m", (0, 0)), mem), 0.0)

    def test_bag_tried_by_mouse_with_room_is_skipped_then_expires(self) -> None:
        mem = _mem()
        mem.equipment[(3, 0)] = ("bags", {"position": [3, 0], **HIDDEN})
        # полная мышь стоит на мешке — не проверка (ей просто некуда брать)
        column.note_bag_visits(mem, [mouse("full", (3, 0), coins=5)], 100)
        self.assertGreater(column.hidden_bag_value((3, 0), mouse("m", (0, 0)), mem), 0.0)
        # мышь с местом стоит на мешке, а он всё ещё виден — содержимое ей не нужно: не цель
        column.note_bag_visits(mem, [mouse("a", (3, 0), coins=1)], 101)
        self.assertEqual(column.hidden_bag_value((3, 0), mouse("m", (0, 0)), mem), 0.0)
        column.note_bag_visits(mem, [], 101 + column.BAG_TRIED_TTL)
        self.assertGreater(column.hidden_bag_value((3, 0), mouse("m", (0, 0)), mem), 0.0)

    def test_trim_stops_on_hidden_bag(self) -> None:
        mem = _mem()
        mem.equipment[(2, 0)] = ("bags", {"position": [2, 0], **HIDDEN})
        path = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
        out = _trim_path_for_loot(path, 0, 0, 5, 2, {}, mem, set())
        self.assertEqual(out, [(1, 0), (2, 0)])
        full = _trim_path_for_loot(path, 5, 0, 5, 2, {"boots": 1, "cap": 1, "armor": 1, "belt": 0}, mem, set())
        self.assertEqual(full, path)  # полный карман — не останавливаемся

    def test_legacy_mouse_targets_nearby_hidden_bag(self) -> None:
        bot_config.configure("all=0")
        mem = _mem()
        st = {
            "roundId": "r-loot", "turnNo": 50,
            "cells": [[x, y] for x in range(0, 20) for y in range(0, 3)],
            "mice": [mouse("m", (0, 1))],
            "bags": [{"position": [2, 2], **HIDDEN}],
        }
        _, paths = plan_moves_with_paths(st, mem)
        self.assertEqual(paths["m"][-1], [2, 2])


class FollowerOffLayerLootTests(FlagCase):
    def _setup(self, follower_hp=100):
        mem = _mem()
        mem.exit_pos = (0, 455)
        trail = {(x, 1) for x in range(0, 12)}
        mem.verified_safe.update(trail)
        mem.cells.update(trail)
        mem.cells.update((3, y) for y in range(2, 5))  # известные, но непроверенные клетки вбок
        mem.equipment[(3, 4)] = ("bags", {"position": [3, 4], **HIDDEN})
        # разведчик рядом (не догоняем), ведомый — с 2 монетами (не разведчик)
        mice = [mouse("s", (4, 1), cap=1), mouse("f", (0, 1), hp=follower_hp, coins=column.SCOUT_DROP_COINS)]
        plan = column.plan_turn(mice, mem, 50)
        return mem, mice, plan

    def test_follower_steps_up_to_three_cells_off_layer_for_bag(self) -> None:
        mem, mice, plan = self._setup()
        self.assertEqual(column.role_of(plan, "f"), column.FOLLOWER)
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertEqual(path, [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (3, 4)])

    def test_weak_follower_only_one_cell_off_layer(self) -> None:
        mem, mice, plan = self._setup(follower_hp=50)
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertNotIn((3, 4), path)
        self.assertTrue(all(c in mem.verified_safe or c in plan.positions.values() for c in path))

    def test_off_layer_never_through_fog_or_traps(self) -> None:
        mem, mice, plan = self._setup()
        mem.cells.discard((3, 3))  # разрыв знания — туман
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertNotIn((3, 4), path)
        mem.cells.add((3, 3))
        mem.known_traps[(3, 2)] = 1
        path = column.follower_path(plan, mice[1], mem, set(), {}, set(), False)
        self.assertNotIn((3, 4), path)


if __name__ == "__main__":
    unittest.main()
