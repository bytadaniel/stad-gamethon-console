import json
import unittest

from .memory import MapMemory
from .navigation import evacuation_route
from .planner import plan_moves_with_paths


class NavigationTests(unittest.TestCase):
    def test_ring_gate_requires_sideways_and_outward_detour_then_reaches_exit(self):
        # A closed ring with one southern gate. Heading straight inward hits
        # the eastern wall; the valid route first goes sideways and outward.
        walls = {(x, y) for x in range(7, 14) for y in range(7, 14)
                 if x in (7, 13) or y in (7, 13)} - {(10, 13)}
        floor = {(x, y) for x in range(21) for y in range(21)} - walls
        memory = MapMemory()
        position, facing = [17, 10], "up"
        def frame(turn):
            return {"roundId": "ring", "turnNo": turn, "size": [21, 21],
                    "cells": [list(p) for p in floor], "walls": [list(p) for p in walls],
                    "mice": [{"id": "m", "position": position[:], "facing": facing,
                              "hp": 100, "speed": 5, "pocket": {"coins": 1}}]}
        memory.update(frame(100))
        crossed_gate = False
        for turn in range(107, 130):
            command, _ = plan_moves_with_paths(frame(turn), memory)
            path = next((a.get("path", []) for a in command["mice"] if a["id"] == "m"), [])
            self.assertTrue(path, f"navigation stalled at {position}")
            for p in path:
                self.assertIn(tuple(p), floor)
                self.assertEqual(sum(abs(a-b) for a,b in zip(position,p)),1)
                dx,dy=p[0]-position[0],p[1]-position[1]
                facing = {(1,0):"right",(-1,0):"left",(0,1):"down",(0,-1):"up"}[(dx,dy)]
                position=p
                crossed_gate |= p == [10,13]
            if position == [10,10]:
                break
        self.assertTrue(crossed_gate)
        self.assertEqual(position,[10,10])

    def test_unknown_route_is_only_a_hypothesis_and_turns_to_inspect(self):
        memory=MapMemory()
        memory.arena_w=memory.arena_h=21
        memory.exit_center=(10,10)
        memory.known={(17,10),(16,10)}
        path,look=evacuation_route("m",(17,10),"up",memory,set(),set(),set())
        self.assertEqual(path,[(16,10)])
        path,look=evacuation_route("m",(16,10),"up",memory,set(),set(),set())
        self.assertEqual(path,[])
        self.assertEqual(look,"left")

    def test_new_pit_invalidates_cached_route_without_entering_it(self):
        memory=MapMemory()
        memory.arena_w=memory.arena_h=21
        memory.exit_center=(10,10)
        memory.known={(x,y) for x in range(21) for y in range(21)}
        evacuation_route("m",(17,10),"left",memory,set(),set(),set())
        memory.remember_trap((15,10),"pit")
        path,_=evacuation_route("m",(17,10),"left",memory,set(),set(),set())
        self.assertNotIn((15,10),path)
        self.assertEqual(path[-1],(10,10))

    def test_route_survives_snapshot_and_does_not_change_for_new_frontier(self):
        memory=MapMemory()
        memory.known={(x,y) for x in range(21) for y in range(21)}
        memory.arena_w=memory.arena_h=21
        memory.exit_center=(10,10)
        first=evacuation_route("m",(17,10),"left",memory,set(),set(),set())
        restored=MapMemory()
        self.assertTrue(restored.load_snapshot(json.loads(json.dumps(memory.to_snapshot("r")))))
        restored.frontiers.add((18,10))
        self.assertEqual(first,evacuation_route("m",(17,10),"left",restored,set(),set(),set()))


if __name__ == "__main__":
    unittest.main()
