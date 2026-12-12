"""Regression scenarios extracted from the real round-47 failure patterns."""
import unittest

from .memory import MapMemory
from .pathfinding import _is_sealed_pocket, ball_danger_cells
from .squad import _same_branch, plan_squad
from .tactics import emit_mouse_command
from .test_squad import branching


class Round47Tests(unittest.TestCase):
    def test_fragile_follower_does_not_sidestep_onto_unverified_floor(self):
        memory=MapMemory();memory.turn=100
        memory.known={(10,10),(10,9),(11,10)}
        memory.safe_walked={(10,10),(10,9)}
        commands,paths=[],{}
        emit_mouse_command('weak',(10,10),5,'up',[],[(10,9)],memory,set(),
                           {(10,10),(10,9)},{0:{(10,9)}},commands,paths,
                           known_only=True,verified_only=True)
        self.assertFalse(any(c.get('path') for c in commands))

    def crossing(self, loot=None):
        memory=MapMemory()
        memory.turn=640
        memory.known={(x,y) for x in range(63,73) for y in (259,260)}|{(x,261) for x in range(63,69)}
        memory.walls={(62,260),(73,260)}
        memory.known.update(memory.walls)
        danger=ball_danger_cells({'traps':[{'type':'ball','position':[68,260],'facing':'right'}]},memory)
        commands,paths=[],{}
        emit_mouse_command('m',(68,261),5,'up',[],[(68,260),(68,259),(69,259),(70,259)],
                           memory,danger,{(68,261)},{},commands,paths,
                           stop_on_loot=loot,ball_danger=danger,known_only=True)
        return commands[0],danger

    def test_constant_ball_crossing_uses_neighboring_safe_crossing(self):
        command,danger=self.crossing()
        path=command['path']
        self.assertIn([67,260],path)
        self.assertEqual(path[-1],[68,259])
        self.assertTrue(all(tuple(p) not in danger for p in path))

    def test_ball_detour_still_stops_on_needed_cheese(self):
        command,_=self.crossing({(67,261)})
        self.assertEqual(command['path'],[[67,261]])

    def test_visible_ball_can_bounce_off_a_wall_in_unexplored_space(self):
        memory=MapMemory()
        memory.turn=540
        memory.known={(242,y) for y in range(511,519)}|{(243,514)}
        danger=ball_danger_cells({'traps':[{'type':'ball','position':[242,513],'facing':'up'}]},memory)
        self.assertIn((242,514),danger)
        self.assertNotIn((242,516),danger)
        self.assertGreater(memory.ball_lanes[(242,514)],memory.turn)

    def test_small_unknown_shortcut_is_not_a_sealed_dead_end(self):
        memory=MapMemory()
        # A long known U detour connects adjacent endpoints. The unknown
        # cell between them can replace the entire detour with two steps.
        memory.known={(10,y) for y in range(10,21)}|{(12,y) for y in range(10,21)}|{(11,20)}
        memory.walls={(11,9),(11,11)}
        memory.known.update(memory.walls)
        self.assertFalse(_is_sealed_pocket((11,10),(10,10),memory))
        memory.known.remove((12,10));memory.walls.add((12,10));memory.known.add((12,10))
        self.assertTrue(_is_sealed_pocket((11,10),(10,10),memory))

    def test_parallel_lanes_are_one_branch_but_wall_separated_corridors_are_not(self):
        a=[(x,50) for x in range(69,59,-1)]
        b=[(70,49)]+[(x,49) for x in range(69,49,-1)]
        floor={(x,y) for x in range(50,71) for y in (49,50)}
        self.assertTrue(_same_branch(a,b,floor))
        c=[(70,49),(70,48)]+[(x,48) for x in range(69,49,-1)]
        divided={(x,y) for x in range(50,71) for y in (48,50)}|{(70,49)}
        self.assertFalse(_same_branch(a,c,divided))

    def test_cancelled_regroup_target_is_not_immediately_selected_again(self):
        memory,mice=branching()
        memory.known.update((x,50) for x in range(54,60));memory.frontiers.add((54,50))
        plan_squad(mice,memory,set(),set())
        self.assertEqual(memory.squad_state['goal'],[54,50])
        memory.squad_state.update(progress_turn=memory.turn-16,best_remaining=0)
        plan_squad(mice,memory,set(),set())
        self.assertNotEqual(memory.squad_state['goal'],[54,50])
        self.assertIn([54,50],[r[0] for r in memory.squad_state['rejected']])

    def test_known_route_longer_than_local_search_limit_is_rejoin_not_unknown(self):
        memory=MapMemory()
        memory.turn=100
        memory.exit_center=(100,100)
        memory.known={(10,y) for y in range(10,91)}|{(20,y) for y in range(10,91)}|{(x,90) for x in range(10,21)}
        memory.frontiers={(10,13)}
        mice=[{'id':'a','position':[10,10],'hp':100},
              {'id':'b','position':[10,11],'hp':100},
              {'id':'remote','position':[20,10],'hp':100}]
        memory.squad_state={'version':2,'members':['a','b','remote'],'phase':'regroup',
                            'anchor':[10,10],'goal':[10,10],'base_radius':128,
                            'assignments':{},'rejected':[],'since':100,'progress_turn':100,
                            'best_remaining':10000,'reason':'deeper_passage_confirmed'}
        orders=plan_squad(mice,memory,set(),set())
        self.assertEqual(orders['remote'].role,'rejoin')
        self.assertEqual(orders['remote'].reason,'known_long_route')
        self.assertEqual(len(orders['remote'].path),60)
        self.assertTrue(all(p in memory.known for p in orders['remote'].path))

    def test_disconnected_connection_job_is_stable_and_aims_toward_squad(self):
        memory=MapMemory()
        memory.turn=100;memory.arena_w=memory.arena_h=201;memory.exit_center=(180,50)
        memory.known={(x,10) for x in range(20,26)}|{(x,10) for x in range(80,101)}
        memory.frontiers={(25,10),(80,10),(100,10)}
        mice=[{'id':'a','position':[20,10],'hp':100},
              {'id':'b','position':[21,10],'hp':100},
              {'id':'remote','position':[90,10],'hp':100}]
        first=plan_squad(mice,memory,set(),set())['remote']
        self.assertEqual(first.target,(80,10))
        memory.turn+=1;memory.known.add((79,10));memory.frontiers.add((79,10))
        mice[-1]['position']=[89,10]
        second=plan_squad(mice,memory,set(),set())['remote']
        self.assertEqual(second.target,first.target)


if __name__=='__main__':
    unittest.main()
