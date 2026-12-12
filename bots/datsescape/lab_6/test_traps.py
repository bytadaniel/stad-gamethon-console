"""Тесты пакета C: память ловушек, таймер N+5, локализация, безопасный слой."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import config as cfg  # noqa: E402
import traps  # noqa: E402
from planner import MapMemory, PathCosts, plan_moves_with_paths  # noqa: E402

RID = "r-trap"


def _mouse(mid: str, pos, hp: int = 100) -> dict:
    return {"id": mid, "position": list(pos), "facing": "right", "speed": 5, "hp": hp,
            "pocket": {"coins": 0, "cheese": 0}}


def _state(turn: int, mice, moves=(), cells=None, trap_events=None) -> dict:
    st = {"roundId": RID, "turnNo": turn, "mapSize": [900, 900],
          "cells": cells if cells is not None else [[x, 100] for x in range(90, 130)],
          "mice": mice, "moves": list(moves)}
    if trap_events is not None:
        st["trapEvents"] = trap_events
    return st


def _feed(mem: MapMemory, st: dict) -> None:
    mem.update(st)
    traps.on_update(st, mem)


def _send(mem: MapMemory, mid: str, cells) -> None:
    """Как планировщик: новый объект пути (без стартовой клетки)."""
    mem.last_sent_paths[mid] = [tuple(c) for c in cells]


class TrapLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = cfg.flags_dict()
        cfg.configure("all=0,trap_layer=1")

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(cfg.FLAGS, k, v)

    def _start(self, turn: int = 40, pos=(100, 100)) -> MapMemory:
        mem = MapMemory()
        _feed(mem, _state(turn, [_mouse("m", pos)]))
        return mem

    def test_hatch_localised_at_position_and_prefix_is_safe(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100), (103, 100), (104, 100), (105, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 5, "steps": 3, "completed": False,
              "alive": True, "position": [103, 100], "reason": "trap"}
        _feed(mem, _state(41, [_mouse("m", (103, 100), 50)], [mv]))
        self.assertEqual(traps.known_traps(mem), {(103, 100): ("pit", 40)})
        self.assertTrue(traps.is_safe(mem, (101, 100)))
        self.assertTrue(traps.is_safe(mem, (102, 100)))
        self.assertFalse(traps.is_safe(mem, (103, 100)))
        # клетки после точки усечения не пройдены
        self.assertFalse(traps.is_safe(mem, (104, 100)))
        self.assertFalse(traps.is_safe(mem, (105, 100)))
        self.assertEqual(mem.known_pits, {(103, 100): 40})

    def test_teleport_cell_is_path_cell_not_destination(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100), (103, 100), (104, 100), (105, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 5, "steps": 2, "completed": False,
              "alive": True, "position": [110, 100], "reason": "teleport"}
        _feed(mem, _state(41, [_mouse("m", (110, 100))], [mv]))
        self.assertEqual(traps.known_traps(mem), {(102, 100): ("teleport", 40)})
        self.assertTrue(traps.is_safe(mem, (101, 100)))
        self.assertFalse(traps.is_safe(mem, (103, 100)))
        # точка прибытия — не ловушка и не «проверена»
        self.assertFalse(traps.is_known_trap(mem, (110, 100)))
        self.assertFalse(traps.is_safe(mem, (110, 100)))

    def test_teleport_with_zero_steps_is_start_cell(self) -> None:
        mem = self._start(pos=(100, 100))
        _send(mem, "m", [(101, 100), (102, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 2, "steps": 0, "completed": False,
              "alive": True, "position": [108, 100], "reason": "teleport"}
        _feed(mem, _state(41, [_mouse("m", (108, 100))], [mv]))
        self.assertEqual(set(traps.known_traps(mem)), {(100, 100)})

    def test_stale_path_is_not_used_for_teleport(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100)])
        # ход 40: мышь не получала новый путь (лечилась) -> last_sent_paths старый
        _feed(mem, _state(41, [_mouse("m", (100, 100))]))
        mv = {"mouseId": "m", "action": "move", "requested": 2, "steps": 1, "completed": False,
              "alive": True, "position": [109, 100], "reason": "teleport"}
        _feed(mem, _state(42, [_mouse("m", (109, 100))], [mv]))
        self.assertEqual(traps.known_traps(mem), {})
        self.assertNotIn((109, 100), mem.known_traps)  # legacy-фолбэк на position исправлен

    def test_ball_kill_is_not_a_hatch(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 2, "steps": 2, "completed": False,
              "alive": False, "position": [102, 100], "reason": "trap"}
        ev = [{"mouseId": "m", "position": [102, 100], "type": "ball"}]
        _feed(mem, _state(41, [], [mv], trap_events=ev))
        self.assertEqual(traps.known_traps(mem), {})

    def test_reactivation_timer_n_plus_5(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 2, "steps": 2, "completed": True,
              "alive": True, "position": [102, 100], "reason": "trap"}
        _feed(mem, _state(41, [_mouse("m", (102, 100), 50)], [mv]))  # сработал на ходе 40
        for turn in (41, 42, 43, 44):
            pits, tps, inactive = traps.trap_sets(mem, turn)
            self.assertIn((102, 100), inactive, turn)
            self.assertFalse(traps.trap_active(mem, (102, 100), turn))
        pits, tps, inactive = traps.trap_sets(mem, 45)
        self.assertIn((102, 100), pits)
        self.assertTrue(traps.trap_active(mem, (102, 100), 45))

    def test_normal_move_marks_walked_only_if_consistent(self) -> None:
        mem = self._start()
        _send(mem, "m", [(101, 100), (102, 100), (103, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 3, "steps": 2, "completed": False,
              "alive": True, "position": [102, 100], "reason": "wall"}
        _feed(mem, _state(41, [_mouse("m", (102, 100))], [mv]))
        self.assertTrue(traps.is_safe(mem, (101, 100)))
        self.assertTrue(traps.is_safe(mem, (102, 100)))
        self.assertFalse(traps.is_safe(mem, (103, 100)))

    def test_spawn_zone_is_safe_within_radius(self) -> None:
        cells = [[x, 100] for x in range(0, 40)]
        mem = MapMemory()
        _feed(mem, _state(1, [_mouse("m", (0, 100))], cells=cells))
        self.assertTrue(traps.is_safe(mem, (traps.SPAWN_SAFE_RADIUS, 100)))
        self.assertFalse(traps.is_safe(mem, (traps.SPAWN_SAFE_RADIUS + 1, 100)))
        # зона растёт с новыми клетками
        mem2 = MapMemory()
        _feed(mem2, _state(1, [_mouse("m", (0, 100))], cells=[[x, 100] for x in range(0, 5)]))
        self.assertFalse(traps.is_safe(mem2, (10, 100)))
        _feed(mem2, _state(2, [_mouse("m", (0, 100))], cells=[[x, 100] for x in range(5, 15)]))
        self.assertTrue(traps.is_safe(mem2, (10, 100)))

    def test_respawn_adds_spawn_zone(self) -> None:
        mem = self._start(turn=200, pos=(100, 100))  # turn > 10: не спавн
        self.assertFalse(traps.is_safe(mem, (300, 101)))
        cells = [[300, y] for y in range(100, 110)]
        _feed(mem, _state(201, [_mouse("m", (300, 100))], cells=cells))
        self.assertTrue(traps.is_safe(mem, (300, 109)))

    def test_adjust_costs_keeps_safe_cheap(self) -> None:
        c = PathCosts()
        traps.adjust_costs(c, {"hp": 100}, MapMemory())
        self.assertGreater(c.known, 1.0)
        self.assertGreater(c.fog, PathCosts().fog)
        self.assertEqual(c.safe, PathCosts().safe)
        c2 = PathCosts()
        traps.adjust_costs(c2, {"hp": 50}, MapMemory())
        self.assertGreater(c2.known, c.known)

    def test_planner_never_ends_turn_on_inactive_trap(self) -> None:
        mem = MapMemory()
        cells = [[x, 100] for x in range(400, 460)]
        mice = [_mouse("m", (440, 100))]
        st0 = {"roundId": RID, "turnNo": 40, "mapSize": [900, 900], "cells": cells, "mice": mice}
        plan_moves_with_paths(st0, mem)
        # Люк на (445,100), сработал на ходе 40 (бот видит на 41) — неактивен ходы 41..44
        _send(mem, "m", [(441, 100), (442, 100), (443, 100), (444, 100), (445, 100)])
        mv = {"mouseId": "m", "action": "move", "requested": 5, "steps": 5, "completed": True,
              "alive": True, "position": [445, 100], "reason": "trap"}
        # другая мышь стоит у трапа, цель — монета ровно на люке
        st1 = {"roundId": RID, "turnNo": 41, "mapSize": [900, 900], "cells": cells,
               "mice": [_mouse("m", (445, 100), 50), _mouse("k", (440, 100))],
               "coins": [[445, 100, 1]], "moves": [mv]}
        cmd, _ = plan_moves_with_paths(st1, mem)
        self.assertIn((445, 100), mem.known_pits)
        for c in cmd["mice"]:
            if c.get("path"):
                self.assertNotEqual(c["path"][-1], [445, 100])
        # на ходе 45 люк активен: ни один путь через него не проходит
        st2 = dict(st1, turnNo=45, moves=[], mice=[_mouse("k", (440, 100))], coins=[[450, 100, 1]])
        mem.last_sent_paths.clear()
        cmd2, _ = plan_moves_with_paths(st2, mem)
        for c in cmd2["mice"]:
            self.assertNotIn([445, 100], c.get("path") or [])


class WalkedCellsTests(TrapLayerTests):
    def test_walked_unseen_cells_are_known_and_the_rest_of_the_path_is_not(self) -> None:
        # r20261212-150438, lab_3-3 6cd77691: 60 пройденных клеток не попали в кадры, и дорога к выходу порвалась
        seen = [[x, 100] for x in range(90, 101)]
        way = [(101, 100), (102, 100), (103, 100), (104, 100), (105, 100)]
        for reason, steps, pos, walked in (("wall", 2, (102, 100), 2), ("", 5, (105, 100), 5),
                                           ("trap", 3, (103, 100), 3), ("collision", 1, (101, 100), 1), ("wall", 2, (103, 100), 0)):
            mem = MapMemory()
            _feed(mem, _state(40, [_mouse("m", (100, 100))], cells=seen))
            _send(mem, "m", way)
            mv = {"mouseId": "m", "steps": steps, "position": list(pos), **({"reason": reason} if reason else {})}
            end = pos if walked else (100, 100)
            _feed(mem, _state(41, [_mouse("m", end)], moves=[mv], cells=seen))
            self.assertEqual(mem.cells & set(way), set(way[:walked]), (reason, steps))
            self.assertFalse(mem.cells & mem.walls)


if __name__ == "__main__":
    unittest.main()
