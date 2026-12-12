import unittest

from .planner import MapMemory, plan_moves_with_paths


def state(turn=1, **extra):
    return {"roundId": "r", "turnNo": turn, "size": [900, 900],
            "mice": [{"id": "m", "position": [10, 10], "hp": 100, "speed": 5}],
            "cells": [[x, 10] for x in range(10, 20)], **extra}


class TrapTests(unittest.TestCase):
    def test_pit_is_learned_from_surviving_move_without_trap_events(self):
        memory = MapMemory()
        memory.safe_walked.add((11, 10))
        memory.locked_paths["other"] = ((15, 10), [(11, 10), (12, 10)], 20)
        memory.update(state(moves=[{"mouseId": "m", "reason": "trap", "alive": True, "steps": 1, "position": [11, 10]}]))
        self.assertIn((11, 10), memory.pits)
        self.assertNotIn((11, 10), memory.safe_walked)
        self.assertNotIn((11, 10), memory.frontiers)
        self.assertFalse(memory.locked_paths)

    def test_fallback_search_and_cached_route_cannot_cross_known_pit(self):
        for hp in [25, 100]:
            with self.subTest(hp=hp):
                memory = MapMemory()
                memory.remember_trap((11, 10), "pit")
                memory.locked_paths["m"] = ((19, 10), [(11, 10), (12, 10)], 20)
                frame = state()
                frame["mice"][0].update(hp=hp, equipment={"cap": 1})
                command, paths = plan_moves_with_paths(frame, memory)
                for action in command["mice"]:
                    self.assertNotIn([11, 10], action.get("path", []))
                self.assertNotIn([11, 10], paths.get("m", []))

    def test_teleport_remembers_entrance_instead_of_landing(self):
        for steps in [0, 1]:
            with self.subTest(steps=steps):
                memory = MapMemory()
                memory.update(state())
                memory.remember_command({"mice": [{"id": "m", "path": [[11, 10], [12, 10]]}]}, 1)
                memory.update(state(2, moves=[{"mouseId": "m", "reason": "teleport", "steps": steps, "position": [30, 40]}]))
                self.assertIn((10, 10) if steps == 0 else (11, 10), memory.teleports)
                self.assertNotIn((30, 40), memory.teleports | memory.pits)

    def test_events_keep_types_and_ambiguous_death_does_not_invent_pit(self):
        memory = MapMemory()
        memory.update(state(trapEvents=[
            {"type": "ball", "position": [11, 10]},
            {"type": "teleport", "position": [12, 10]},
            {"type": "pit", "position": [13, 10]},
        ], moves=[{"reason": "trap", "alive": False, "position": [14, 10]}]))
        self.assertEqual(memory.pits, {(13, 10)})
        self.assertEqual(memory.teleports, {(12, 10)})

    def test_known_pit_persists_after_cooldown_and_visible_floor(self):
        memory = MapMemory()
        memory.remember_trap((11, 10), "pit")
        memory.update(state(100))
        self.assertIn((11, 10), memory.pits)
        self.assertNotIn((11, 10), memory.frontiers)

    def test_adjacent_cheese_pickup_not_overridden_by_frontier(self):
        memory = MapMemory()
        memory.frontiers.add((15, 10))
        st = state(10, cells=[[10, 10], [11, 10], [12, 10], [13, 10], [14, 10], [15, 10]])
        st["cheese"] = [[11, 10]]
        st["mice"][0]["hp"] = 50
        cmd, _ = plan_moves_with_paths(st, memory)
        self.assertEqual(cmd["mice"][0]["path"], [[11, 10]])

    def test_cheese_is_reserved_for_oneshot_mouse_over_healthy_mouse(self):
        memory = MapMemory()
        memory.frontiers.add((16, 10))
        st = state(15, cells=[[x, y] for x in range(10, 17) for y in (10, 11)])
        st["mice"] = [
            {"id": "m_full", "position": [10, 10], "hp": 100, "speed": 5, "facing": "right", "pocket": {"cheese": 0, "coins": 0}, "equipment": {"cap": 0, "belt": 0}},
            {"id": "m_low", "position": [15, 10], "hp": 50, "speed": 5, "facing": "left", "pocket": {"cheese": 0, "coins": 0}, "equipment": {"cap": 0, "belt": 0}},
        ]
        st["cheese"] = [[12, 10]]
        cmd, _ = plan_moves_with_paths(st, memory)
        by_id = {c["id"]: c["path"] for c in cmd["mice"]}
        self.assertEqual(by_id["m_low"][-1], [12, 10])
        self.assertNotEqual(by_id["m_full"][-1], [12, 10])

    def test_dropped_nonempty_bag_is_collected_with_high_priority(self):
        memory = MapMemory()
        memory.frontiers.add((18, 10))
        st = state(15, cells=[[x, 10] for x in range(10, 19)])
        st["bags"] = [{"position": [13, 10], "cheese": 0, "coins": 2, "boots": 0, "belt": 0, "armor": 0, "cap": 0}]
        cmd, _ = plan_moves_with_paths(st, memory)
        self.assertEqual(cmd["mice"][0]["path"][-1], [13, 10])

    def test_belt_prioritized_for_fuller_pocket_and_unreachable_skipped(self):
        memory = MapMemory()
        memory.frontiers.add((19, 10))
        # m_empty at x=10 is separated from belt at x=13 by wall at x=11, while m_rich at x=16 can reach it
        st = state(15, cells=[[x, y] for x in range(10, 20) for y in (10, 11) if not (x == 11 and y in (10, 11))])
        st["walls"] = [[11, 10], [11, 11]]
        st["mice"] = [
            {"id": "m_empty", "position": [10, 10], "hp": 100, "speed": 5, "facing": "right", "pocket": {"cheese": 0, "coins": 0}, "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0}},
            {"id": "m_rich", "position": [16, 10], "hp": 100, "speed": 5, "facing": "left", "pocket": {"cheese": 1, "coins": 4}, "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0}},
        ]
        st["belts"] = [[13, 10]]
        cmd, _ = plan_moves_with_paths(st, memory)
        by_id = {c["id"]: c.get("path", []) for c in cmd["mice"]}
        self.assertEqual(by_id["m_rich"][-1], [13, 10])

    def test_solo_mouse_with_hp_or_loot_never_recalls(self):
        for overrides in (
            {"hp": 100, "pocket": {"cheese": 0, "coins": 0}, "equipment": {"cap": 0, "armor": 0, "boots": 0, "belt": 0}},
            {"hp": 50, "pocket": {"cheese": 0, "coins": 1}, "equipment": {"cap": 0, "armor": 0, "boots": 0, "belt": 0}},
            {"hp": 50, "pocket": {"cheese": 1, "coins": 0}, "equipment": {"cap": 0, "armor": 0, "boots": 0, "belt": 0}},
            {"hp": 50, "pocket": {"cheese": 0, "coins": 0}, "equipment": {"cap": 1, "armor": 0, "boots": 0, "belt": 0}},
        ):
            memory = MapMemory()
            memory.spawn_center = (10, 10)
            memory.best_r = 200
            st = state(200, cells=[[10, 10], [11, 10]])
            st["mice"] = [{"id": "solo", "position": [10, 10], "speed": 5, "facing": "right", **overrides}]
            cmd, _ = plan_moves_with_paths(st, memory)
            self.assertFalse(cmd.get("recall"))

    def test_mouse_waits_at_crosswise_ball_instead_of_fleeing(self):
        memory = MapMemory()
        memory.frontiers.add((16, 10))
        st = state(20, cells=[[x, 10] for x in range(10, 17)] + [[13, 9], [13, 11]])
        st["mice"] = [{"id": "m1", "position": [12, 10], "hp": 100, "speed": 5, "facing": "right", "pocket": {"cheese": 0, "coins": 0}, "equipment": {}}]
        st["traps"] = [{"position": [13, 9], "type": "ball", "facing": "down"}]
        cmd, _ = plan_moves_with_paths(st, memory)
        self.assertEqual(cmd["mice"][0], {"id": "m1", "facing": "right"})

    def test_late_turn_oneshot_mouse_still_collects_cheese(self):
        memory = MapMemory()
        memory.frontiers.add((20, 10))
        st = state(895, cells=[[x, 10] for x in range(10, 21)])
        st["mice"] = [{"id": "m1", "position": [10, 10], "hp": 50, "speed": 5, "facing": "right", "pocket": {"cheese": 0, "coins": 0}, "equipment": {}}]
        st["cheese"] = [[13, 10]]
        cmd, _ = plan_moves_with_paths(st, memory)
        self.assertEqual(cmd["mice"][0]["path"][-1], [13, 10])

    def test_remembered_ball_trajectory_prevents_blind_collision(self):
        memory = MapMemory()
        # Corridor y=239 bounded by walls at x=290 and x=301; ball seen at (293, 239) facing right on t=451
        corridor_cells = [[x, 239] for x in range(291, 301)] + [[x, 240] for x in range(291, 301)]
        walls = [[290, 239], [301, 239], [290, 240], [301, 240]]
        memory.frontiers.add((291, 238))
        st1 = state(451, cells=corridor_cells + [[291, 238]], walls=walls, traps=[{"position": [293, 239], "type": "ball", "facing": "right"}])
        st1["mice"] = [{"id": "m1", "position": [300, 239], "hp": 75, "speed": 7, "facing": "up"}]
        plan_moves_with_paths(st1, memory)
        # t=452, t=453: mouse turned away so traps is empty, but ball rebounds off walls onto [293, 239] at t=453->454
        st2 = state(452, cells=[[x, 240] for x in range(291, 301)])
        st2["mice"] = [{"id": "m1", "position": [294, 240], "hp": 75, "speed": 7, "facing": "left"}]
        plan_moves_with_paths(st2, memory)
        st3 = state(453, cells=[[291, 240], [292, 240], [293, 240], [294, 240]])
        st3["mice"] = [{"id": "m1", "position": [293, 240], "hp": 75, "speed": 7, "facing": "left"}]
        cmd3, _ = plan_moves_with_paths(st3, memory)
        path = cmd3["mice"][0].get("path", [])
        self.assertNotIn([293, 239], path)

    def test_spawn_exit_orders_closest_mouse_first_and_avoids_final_collisions(self):
        memory = MapMemory()
        room = [[x, y] for x in range(10, 13) for y in range(10, 13)]
        corridor = [[x, 10] for x in range(13, 19)]
        st = state(1, cells=room + corridor)
        # Put farthest mouse first in list, closest-to-door mouse last
        st["mice"] = [
            {"id": "m_far", "position": [10, 12], "hp": 100, "speed": 5, "facing": "right"},
            {"id": "m_mid", "position": [10, 10], "hp": 100, "speed": 5, "facing": "right"},
            {"id": "m_2", "position": [11, 10], "hp": 100, "speed": 5, "facing": "right"},
            {"id": "m_side", "position": [12, 11], "hp": 100, "speed": 5, "facing": "up"},
            {"id": "m_door", "position": [12, 10], "hp": 100, "speed": 5, "facing": "right"},
        ]
        cmd, _ = plan_moves_with_paths(st, memory)
        ends = {c["id"]: tuple(c["path"][-1]) for c in cmd["mice"] if c.get("path")}
        self.assertEqual(len(ends), 5)
        self.assertEqual(len(set(ends.values())), 5)
        self.assertGreater(ends["m_door"][0], ends["m_2"][0])

    def test_solo_pioneer_ignores_dark_dead_pocket_for_deeper_corridor(self):
        memory = MapMemory()
        memory.arena_w = 900
        memory.arena_h = 900
        memory.exit_center = (450, 450)
        memory.best_r = 350
        # Pioneer at (200, 200): small boxed 2x2 dark pocket upward at (200, 198) walled on 3 sides,
        # vs deeper open corridor rightward at (210, 204) toward center (450, 450)
        cells = [[x, 200] for x in range(199, 212)] + [[200, 199], [200, 198]] + [[210, y] for y in range(200, 206)]
        walls = [
            [199, 197], [200, 196], [201, 197], [198, 198], [202, 198],
            [199, 198], [201, 198], [199, 199], [201, 199],
        ]
        st = state(50, cells=cells, walls=walls)
        st["mice"] = [{"id": "pioneer", "position": [200, 200], "hp": 100, "speed": 5, "facing": "right", "equipment": {"armor": 1}}]
        memory.frontiers.update([(200, 198), (210, 205)])
        cmd, _ = plan_moves_with_paths(st, memory)
        path = cmd["mice"][0]["path"]
        self.assertGreater(path[-1][0], 200)
        self.assertNotIn([200, 199], path)

    def test_breakout_and_late_game_pick_up_obvious_nearby_coins(self):
        # Healthy mouse in outer breakout ring (turn 40) grabs obvious coin 5 steps away
        memory = MapMemory()
        cells = [[x, y] for x in range(80, 115) for y in range(80, 115)]
        st = state(40, cells=cells, coins=[[100, 105]])
        st["size"] = [900, 900]
        st["mice"] = [
            {
                "id": "scouter",
                "position": [100, 100],
                "hp": 100,
                "speed": 5,
                "facing": "right",
                "pocket": {"cheese": 1, "coins": 1},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            }
        ]
        cmd, _ = plan_moves_with_paths(st, memory)
        self.assertEqual(cmd["mice"][0]["path"][-1], [100, 105])

        # Late turn (>=680) before exit is found still picks up obvious coin 4 steps away
        st_late = state(700, cells=cells, coins=[[104, 100]])
        st_late["size"] = [900, 900]
        st_late["mice"] = [
            {
                "id": "scouter",
                "position": [100, 100],
                "hp": 100,
                "speed": 5,
                "facing": "down",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            }
        ]
        cmd_late, _ = plan_moves_with_paths(st_late, MapMemory())
        self.assertEqual(cmd_late["mice"][0]["path"][-1], [104, 100])

    def test_belted_mouse_picks_up_third_cheese_when_able(self):
        # Belt increases cheese capacity to 4; carrying 2 coins + 2 cheese should still gather 3rd cheese at d=6
        memory = MapMemory()
        cells = [[x, y] for x in range(190, 220) for y in range(190, 220)]
        st = state(700, cells=cells, cheese=[[206, 200]])
        st["size"] = [900, 900]
        st["mice"] = [
            {
                "id": "belted",
                "position": [200, 200],
                "hp": 100,
                "speed": 5,
                "facing": "right",
                "pocket": {"cheese": 2, "coins": 2},
                "equipment": {"cap": 1, "belt": 1, "armor": 0, "boots": 0},
            }
        ]
        cmd, _ = plan_moves_with_paths(st, memory)
        path = cmd["mice"][0]["path"]
        # Walks straight right toward [206, 200] (5 steps on first turn -> [205, 200])
        self.assertEqual(path, [[201, 200], [202, 200], [203, 200], [204, 200], [205, 200]])

    def test_mouse_on_ball_lane_uses_multi_step_escape_when_1step_blocked(self):
        # Mouse on vertical ball lane (x=20) with wall on left, ally occupying (21,20) final cell,
        # and (20,19)/(20,21) inside ball_danger -> must use 2-step escape to (21,19) or (22,20).
        memory = MapMemory()
        cells = [[x, y] for x in range(18, 25) for y in range(15, 26)]
        walls = [[19, y] for y in range(15, 26)]
        st = state(
            50,
            cells=cells,
            walls=walls,
            traps=[{"position": [20, 23], "type": "ball", "facing": "up"}],
        )
        # First mouse moves to (21, 20), occupying the only safe 1-step neighbor for second mouse
        st["mice"] = [
            {
                "id": "ally",
                "position": [22, 20],
                "hp": 100,
                "speed": 5,
                "facing": "left",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
            {
                "id": "victim",
                "position": [20, 20],
                "hp": 100,
                "speed": 5,
                "facing": "up",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
        ]
        # Give ally a coin on (21, 20) so it stops directly on (21, 20)
        st["coins"] = [[21, 20]]
        cmd, _ = plan_moves_with_paths(st, memory)
        by_id = {c["id"]: c for c in cmd["mice"]}
        self.assertIn("path", by_id["victim"])
        self.assertNotEqual(by_id["victim"]["path"][-1][0], 20)

    def test_one_shot_mice_do_not_rubber_band_mid_corridor(self):
        # Two <=50HP mice 5 steps apart should let the scout finish its short frontier path
        # instead of aborting 1 step short to huddle within distance 3.
        memory = MapMemory()
        cells = [[x, 10] for x in range(10, 26)]
        st = state(30, cells=cells)
        st["size"] = [100, 100]
        st["mice"] = [
            {
                "id": "scout",
                "position": [16, 10],
                "hp": 50,
                "speed": 5,
                "facing": "right",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
            {
                "id": "wing",
                "position": [11, 10],
                "hp": 50,
                "speed": 5,
                "facing": "right",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
        ]
        memory.prev_mouse_ids = {"scout", "wing"}
        memory.locked_goals["scout"] = ((18, 10), 10)
        memory.locked_paths["scout"] = ((18, 10), [(17, 10), (18, 10)], 8)
        cmd, _ = plan_moves_with_paths(st, memory)
        by_id = {c["id"]: c for c in cmd["mice"]}
        self.assertGreater(by_id["scout"]["path"][-1][0], 16)
        self.assertEqual(by_id["scout"]["path"][:2], [[17, 10], [18, 10]])

    def test_blind_heavy_hit_marks_ball_lane_and_ball_persists_past_6_turns(self):
        memory = MapMemory()
        cells = [[x, y] for x in range(15, 25) for y in range(10, 30)]
        walls = [[20, 11], [20, 25]]
        memory.update(state(10, cells=cells, walls=walls, traps=[{"position": [20, 15], "type": "ball", "facing": "down"}]))
        # Look elsewhere for 10 turns (>6, <=14); known-wall ball stays tracked
        for t in range(11, 21):
            st_far = state(t, cells=[[40, 40]])
            st_far["mice"] = [{"id": "m1", "position": [40, 40], "hp": 100, "speed": 5}]
            memory.update(st_far)
        self.assertEqual(len(memory.tracked_balls), 1)
        # Blind -75 HP hit while traps=None marks cell in ball_lanes and clears dead mouse state
        memory.locked_goals["m2"] = ((30, 30), 10)
        st1 = state(21, cells=[[19, 20], [20, 20]])
        st1["mice"] = [
            {"id": "m1", "position": [19, 20], "hp": 100, "speed": 5},
            {"id": "m2", "position": [20, 20], "hp": 100, "speed": 5},
        ]
        memory.update(st1)
        st2 = state(22, cells=[[20, 20]])
        st2["mice"] = [{"id": "m1", "position": [20, 20], "hp": 25, "speed": 5}]
        memory.update(st2)
        self.assertGreaterEqual(memory.ball_lanes.get((20, 20), 0), 30)
        self.assertNotIn("m2", memory.locked_goals)

    def test_sealed_dead_pocket_is_deprioritized_and_narrow_corridor_stops_short(self):
        # 1) Narrow unwalked corridor of frontiers stops 1+ step short instead of marching all steps to the deepest pit.
        memory = MapMemory()
        # Narrow vertical corridor at x=20 going north; [19,21] left unknown so [20,21] and [20,20] are both frontiers
        cells = [[20, y] for y in range(20, 26)]
        walls = [[19, y] for y in range(22, 26)] + [[21, y] for y in range(20, 26)] + [[20, 26]]
        st = state(60, cells=cells, walls=walls)
        st["size"] = [100, 100]
        st["mice"] = [
            {
                "id": "cautious_explorer",
                "position": [20, 25],
                "hp": 100,
                "speed": 5,
                "facing": "up",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            }
        ]
        # Pre-seed already-walked entrance [20,25..22] and pass turn 61 where only [20,21] and [20,20] remain frontiers
        memory.update(st)
        memory.safe_walked.update([(20, 25), (20, 24), (20, 23), (20, 22)])
        memory.frontiers = {(20, 21), (20, 20)}
        st["turnNo"] = 61
        cmd, _ = plan_moves_with_paths(st, memory)
        path = cmd["mice"][0]["path"]
        # Should stop at [20, 21] (or earlier) instead of running through [20, 21] onto [20, 20]
        self.assertEqual(path[-1], [20, 21])

        # 2) Sealed wall pocket is heavily penalized vs an open corridor
        from console.bots.datsescape.bytadaniel_cp_2.pathfinding import _is_sealed_pocket
        mem2 = MapMemory()
        mem2.arena_w, mem2.arena_h = 100, 100
        # Boxed unknown cell (30, 30) behind frontier (30, 31) surrounded by walls at (29,30), (31,30), (30,29)
        mem2.known.update([(30, 31), (29, 30), (31, 30), (30, 29)])
        mem2.walls.update([(29, 30), (31, 30), (30, 29)])
        self.assertTrue(_is_sealed_pocket((30, 30), (30, 31), mem2))

    def test_wounded_regroup_does_not_charge_through_unknown_cells(self):
        # Two <=50 HP mice separated by an unmapped wall must NOT run blindly into unknown cells toward each other
        memory = MapMemory()
        cells = [[x, 10] for x in range(10, 14)] + [[x, 10] for x in range(25, 29)]
        st = state(80, cells=cells)
        st["size"] = [100, 100]
        st["mice"] = [
            {
                "id": "m_west",
                "position": [10, 10],
                "hp": 25,
                "speed": 5,
                "facing": "right",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
            {
                "id": "m_east",
                "position": [28, 10],
                "hp": 30,
                "speed": 5,
                "facing": "left",
                "pocket": {"cheese": 0, "coins": 0},
                "equipment": {"cap": 0, "belt": 0, "armor": 0, "boots": 0},
            },
        ]
        # m_west at (10,10) has unknown cells past (13,10) while (9,10) or local frontier is at (13,10),
        # and no known path connects (10,10) to (28,10), so m_east (28,10) does not pull m_west blindly past (13,10).
        memory.update(st)
        # Only (10..13,10) and (25..28,10) are known; a wall sits at (14,10) unknown to m_west
        from console.bots.datsescape.bytadaniel_cp_2.tactics import select_mouse_goal, select_behavior_profile
        prof = select_behavior_profile(40.0, 24.0, 0, False, 2, memory)
        _, lg = select_mouse_goal("m_west", (10, 10), 0, 2, False, False, st["mice"], None, memory, set(), {(10, 10), (28, 10)}, prof)
        self.assertIsNone(lg)


if __name__ == "__main__":
    unittest.main()
