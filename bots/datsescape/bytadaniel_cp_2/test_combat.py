import unittest

from .memory import MapMemory
from .tactics import select_behavior_profile, try_enemy_dash


def enemy(eid, x, hp=100, **extra):
    return {"id": eid, "position": [x, 10], "facing": "right", "hp": hp,
            "equipment": {}, "seenBy": ["m"], **extra}


class CombatTests(unittest.TestCase):
    def attack(self, enemies, *, cheese=0, traps=(), facing="right"):
        memory = MapMemory()
        memory.turn = 100
        memory.known = {(x, y) for x in range(5, 25) for y in range(5, 16)}
        mouse = {"id": "m", "position": [10, 10], "facing": facing,
                 "hp": 100, "equipment": {}, "pocket": {"cheese": cheese}}
        commands, paths, occupied = [], {}, {(10, 10)}
        profile = select_behavior_profile(400, 200, 0, False, 2, memory)
        try_enemy_dash(mouse, "m", (10, 10), 100, 0, 5, [mouse],
                       {"enemy": enemies, "traps": traps}, memory,
                       occupied, commands, paths, profile)
        return commands, occupied

    def test_prefers_finish_over_first_healthy_target(self):
        commands, occupied = self.attack([enemy("healthy", 12), enemy("finish", 14, 50)])
        self.assertEqual(commands[0]["target"], "finish")
        self.assertIn((13, 10), occupied)
        self.assertNotIn((14, 10), occupied)

    def test_armor_prevents_assuming_lethal_damage(self):
        commands, _ = self.attack([enemy("armored", 12, 1, equipment={"armor": 1}), enemy("finish", 14, 50)])
        self.assertEqual(commands[0]["target"], "finish")

    def test_immunity_and_personal_visibility_are_respected(self):
        for target in [enemy("immune", 12, 1, immunityTurns=1), enemy("unseen", 12, 1, seenBy=["other"])]:
            with self.subTest(target=target["id"]):
                commands, _ = self.attack([target])
                self.assertEqual(commands, [])

    def test_boost_only_finishes_and_preserves_a_cheese(self):
        commands, _ = self.attack([enemy("finish", 20, 50)], cheese=2)
        self.assertTrue(commands[0]["boost"])
        for hp, cheese in [(100, 2), (50, 1)]:
            commands, _ = self.attack([enemy("far", 20, hp)], cheese=cheese)
            self.assertEqual(commands, [])

    def test_ball_crossing_vetoes_dash(self):
        commands, _ = self.attack([enemy("finish", 14, 50)],
                                  traps=[{"position": [12, 8], "facing": "down", "type": "ball"}])
        self.assertEqual(commands, [])

    def test_front_hit_is_not_treated_as_back_hit(self):
        commands, _ = self.attack([enemy("front", 12, 50, facing="left"), enemy("back", 14, 50)])
        self.assertEqual(commands[0]["target"], "back")

    def test_ready_dash_precedes_turn_toward_other_target(self):
        commands, _ = self.attack([enemy("turn", 8, 1), enemy("ready", 14, 50)])
        self.assertEqual(commands[0]["target"], "ready")


if __name__ == "__main__":
    unittest.main()
