import json
import unittest
from unittest.mock import patch
from pathlib import Path

from .memory import MapMemory
from .planner import plan_moves_with_paths
from .strategy import plan_hot_branch
from .pathfinding import _astar


def corridor():
    memory=MapMemory()
    memory.arena_w=memory.arena_h=101;memory.exit_center=(50,50)
    memory.turn=20;memory.respawn_turn=0
    floor={(x,50) for x in range(50,76)}|{(68,49)}|{(x,48) for x in range(50,69)}|{(50,49)}
    memory.walls={(x,y) for x in range(48,78) for y in range(46,53)}-floor
    memory.known=floor|memory.walls
    memory.safe_walked={(x,50) for x in range(65,76)}
    memory.strategy_state={'root':[75,50],'respawn_turn':0,'routes':{}}
    return memory


class StrategyTests(unittest.TestCase):
    def test_respawn_does_not_inherit_the_previous_generations_dead_branch(self):
        memory=corridor()
        memory.strategy_state.update(hot=[50,50],recovery={'target':[75,50]},
                                     progress={'turn':0},inspected_frontiers={'old':[]})
        memory.respawn_turn=10
        mice=[{'id':'new','position':[65,50],'hp':100}]
        plan_hot_branch(mice,memory,set(),set())
        self.assertEqual(memory.branch_plan['goal'],[65,50])
        self.assertNotIn('recovery',memory.strategy_state)
        self.assertNotIn('old',memory.strategy_state['inspected_frontiers'])

    def test_round50_known_maze_keeps_exit_route_and_does_not_promote_closed_tip(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/round50.json').read_text())
        expand=lambda rows:{(x,y) for y,a,b in rows for x in range(a,b+1)}
        memory=MapMemory();memory.turn=400;memory.respawn_turn=0
        memory.arena_w,memory.arena_h=fixture['size'];memory.exit_center=tuple(fixture['exit'])
        memory.walls=expand(fixture['wall_rows'])
        memory.known=expand(fixture['floor_rows'])|memory.walls
        memory.pits=set(map(tuple,fixture['pits']));memory.teleports=set(map(tuple,fixture['teleports']))
        memory.safe_walked=expand(fixture['safe_rows'])
        memory.visited_counts={(x,y):n for x,y,n in fixture['visits']}
        danger=expand(fixture['danger_rows']);ball_danger=expand(fixture['ball_rows'])
        mice=[{'id':'m','position':fixture['position'],'hp':100,'facing':'down'}]
        previous=None;recovery_targets=set()
        # A frozen observation fixture tests navigation only; it cannot tell
        # what the real server would reveal after these changed commands.
        for i in range(60):
            order=plan_hot_branch(mice,memory,danger,ball_danger)['m']
            if i==0:
                self.assertTrue(memory.branch_plan['continuation_complete'])
                self.assertEqual(order.path[0],(636,220))
            self.assertNotEqual(order.target,tuple(fixture['closed_tip']))
            if previous and order.reason=='extend_hot_branch':
                path=memory.strategy_state['routes']['center:m']['path']
                self.assertEqual(path[-1],fixture['exit'])
            if order.reason=='inspect_unresolved_branch':
                recovery_targets.add(order.target)
                self.assertTrue(any((order.target[0]+dx,order.target[1]+dy) not in memory.known
                                    for dx,dy in ((0,1),(1,0),(0,-1),(-1,0))))
            for p in order.path:
                self.assertIn(p,memory.known-memory.walls-memory.pits-memory.teleports)
            if order.path:mice[0]['position']=list(order.path[min(7,len(order.path)-1)])
            previous=order;memory.turn+=1
        self.assertGreater(len(recovery_targets),1)

    def test_partial_search_does_not_promote_a_closed_tip_as_best_branch(self):
        memory=corridor();memory.known.add((75,49));memory.walls.discard((75,49))
        # A partial result points at a fully known dead tip. The genuine
        # research boundary is elsewhere, towards the newly opened doorway.
        memory.known.discard((75,48));memory.walls.discard((75,48))
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left'}]
        def partial(start,goal,*args,**kwargs):
            if kwargs.get('strategic'):return [(64,50),(63,50),(62,50)]
            return _astar(start,goal,*args,**kwargs)
        with patch('console.bots.datsescape.bytadaniel_cp_2.strategy._astar',side_effect=partial):
            order=plan_hot_branch(mice,memory,set(),set())['lead']
        self.assertEqual(order.target,(75,49))
        self.assertEqual(order.path[0],(66,50))
        self.assertFalse(memory.branch_plan['hypotheses']['lead']['center_complete'])
        self.assertEqual(memory.branch_plan['reason'],'exploration_recovery')

    def test_new_observation_and_tactical_risk_do_not_reverse_valid_strategic_route(self):
        memory=corridor()
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left'}]
        first=plan_hot_branch(mice,memory,set(),set())['lead'].path
        memory.visited_counts.update({p:100 for p in first})
        memory.known.add((90,90));memory.turn+=8
        second=plan_hot_branch(mice,memory,set(first),set(first))['lead'].path
        self.assertEqual(first,second)

    def test_repeated_motion_without_information_selects_and_keeps_real_frontier(self):
        memory=corridor();memory.known.add((75,49));memory.walls.discard((75,49))
        memory.known.discard((75,48));memory.walls.discard((75,48))
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left'}]
        plan_hot_branch(mice,memory,set(),set())
        memory.turn+=17
        order=plan_hot_branch(mice,memory,set(),set())['lead']
        self.assertEqual(order.reason,'inspect_unresolved_branch')
        self.assertEqual(order.target,(75,49))
        mice[0]['position']=[66,50];memory.turn+=1
        next_order=plan_hot_branch(mice,memory,set(),set())['lead']
        self.assertEqual(next_order.target,order.target)

    def test_mouse_leaves_known_trap_instead_of_waiting_for_squad(self):
        memory=corridor();memory.pits.add((65,50))
        memory.prev_mouse_ids={'m'}
        frame={'roundId':'r','turnNo':20,'size':[101,101],
               'mice':[{'id':'m','position':[65,50],'hp':100,'facing':'left','speed':5}],
               'cells':[list(p) for p in memory.known-memory.walls],
               'walls':[list(p) for p in memory.walls]}
        commands,_=plan_moves_with_paths(frame,memory)
        self.assertTrue(commands['mice'][0].get('path'))
        self.assertNotEqual(commands['mice'][0]['path'][-1],[65,50])

    def test_partial_map_is_revealed_incrementally_and_all_seven_evacuate(self):
        # A local observation fixture (radius 3), not a claim to reproduce
        # the server's 180-degree visibility implementation.
        walls={(x,y) for x in range(7,14) for y in range(7,14) if x in (7,13) or y in (7,13)}-{(10,13)}
        walls|={(x,y) for x in range(21) for y in range(21) if x in (0,20) or y in (0,20)}
        floor={(x,y) for x in range(21) for y in range(21)}-walls
        mice=[{'id':f'm{i}','position':[16+i%2,7+i//2],'facing':'left','hp':100,'speed':5} for i in range(7)]
        memory=MapMemory();evacuated=set()
        for turn in range(1,81):
            visible={(x,y) for m in mice
                     for x in range(max(0,m['position'][0]-3),min(21,m['position'][0]+4))
                     for y in range(max(0,m['position'][1]-3),min(21,m['position'][1]+4))}
            frame={'roundId':'r','turnNo':turn,'size':[21,21],'mice':mice,
                   'cells':[list(p) for p in floor&visible],'walls':[list(p) for p in walls&visible]}
            if (10,10) in visible:frame['evacuationCells']=[[10,10]]
            commands,_=plan_moves_with_paths(frame,memory)
            actions={a['id']:a for a in commands['mice']}
            final=[]
            for m in mice:
                path=actions.get(m['id'],{}).get('path',[]);previous=m['position']
                for p in path:
                    self.assertIn(tuple(p),floor)
                    self.assertIn(tuple(p),memory.known)
                    self.assertEqual(sum(abs(a-b) for a,b in zip(previous,p)),1)
                    previous=p
                if path:m={**m,'position':path[-1]}
                if m['position']==[10,10]:evacuated.add(m['id'])
                else:final.append(m)
            self.assertEqual(len({tuple(m['position']) for m in final}),len(final))
            mice=final
            if not mice:break
        self.assertEqual(len(evacuated),7)

    def test_hot_branch_and_two_personal_hypotheses_are_distinct(self):
        memory=corridor()
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left'},
              {'id':'follow','position':[67,50],'hp':100,'facing':'left'}]
        orders=plan_hot_branch(mice,memory,set(),set())
        self.assertEqual(orders['lead'].role,'hot_leader')
        self.assertEqual(orders['follow'].role,'join_hot')
        self.assertEqual(memory.branch_plan['goal'],[65,50])
        personal=memory.branch_plan['hypotheses']['follow']
        self.assertEqual(personal['center'][-1],[50,50])
        self.assertEqual(personal['join'][-1],[65,50])

    def test_new_wall_causes_backtracking_to_the_known_junction(self):
        memory=corridor()
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left'},
              {'id':'follow','position':[67,50],'hp':100,'facing':'left'}]
        plan_hot_branch(mice,memory,set(),set())
        memory.walls.add((60,50));memory.turn+=1
        orders=plan_hot_branch(mice,memory,set(),set())
        self.assertEqual(orders['lead'].path[0],(66,50))
        self.assertEqual(memory.branch_plan['reason'],'backtracking_to_junction')
        self.assertTrue(all((60,50) not in o.path for o in orders.values()))

    def test_fragile_front_mouse_yields_scouting_to_nearby_healthy_mouse(self):
        memory=corridor()
        mice=[{'id':'weak','position':[65,50],'hp':20,'facing':'left'},
              {'id':'healthy','position':[67,50],'hp':70,'facing':'left'}]
        orders=plan_hot_branch(mice,memory,set(),set())
        self.assertEqual(memory.branch_plan['leader'],'healthy')
        self.assertEqual(orders['weak'].role,'protected')
        self.assertEqual(orders['weak'].path,[])
        self.assertTrue(orders['healthy'].path)

    def test_hypothesis_never_becomes_a_blind_movement_command(self):
        memory=MapMemory();memory.turn=20;memory.respawn_turn=0
        memory.arena_w=memory.arena_h=101;memory.exit_center=(50,50)
        memory.known={(70,50),(69,50)};memory.safe_walked={(70,50)}
        mice=[{'id':'m','position':[70,50],'hp':100,'facing':'up'}]
        first=plan_hot_branch(mice,memory,set(),set())['m']
        self.assertEqual(first.path,[(69,50)])
        mice[0]['position']=[69,50];memory.turn+=1
        second=plan_hot_branch(mice,memory,set(),set())['m']
        self.assertEqual(second.path,[])
        self.assertEqual(second.look,'left')

    def test_alternative_routes_are_bounded_for_seven_mice(self):
        memory=MapMemory();memory.turn=20;memory.respawn_turn=0
        memory.arena_w=memory.arena_h=101;memory.exit_center=(50,50)
        points=[(70,50),(50,70),(30,50),(50,30),(64,64),(36,36),(64,36)]
        memory.known=set(points);memory.safe_walked=set(points)
        mice=[{'id':str(i),'position':list(p),'hp':100} for i,p in enumerate(points)]
        orders=plan_hot_branch(mice,memory,set(),set())
        self.assertEqual(sum(o.role=='hot_leader' for o in orders.values()),1)
        self.assertLessEqual(sum(o.role=='alternative' for o in orders.values()),2)

    def test_local_heal_preserves_the_strategic_return_target_and_snapshot(self):
        memory=corridor()
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left','speed':5,'pocket':{'cheese':0,'coins':0}},
              {'id':'weak','position':[67,50],'hp':40,'facing':'left','speed':5,'pocket':{'cheese':1,'coins':0}}]
        memory.prev_mouse_ids={'lead','weak'}
        frame={'roundId':'r','turnNo':20,'size':[101,101],'mice':mice,
               'cells':[list(p) for p in memory.known-memory.walls],'walls':[list(p) for p in memory.walls]}
        command,_=plan_moves_with_paths(frame,memory)
        self.assertEqual(next(a for a in command['mice'] if a['id']=='weak').get('heal'),1)
        objective=memory.squad_objectives['weak']
        self.assertEqual(objective['local']['type'],'heal')
        self.assertEqual(objective['local']['resume_target'],objective['target'])
        restored=MapMemory()
        self.assertTrue(restored.load_snapshot(json.loads(json.dumps(memory.to_snapshot('r')))))
        self.assertEqual(restored.strategy_state['hot'],memory.strategy_state['hot'])

    def test_local_loot_is_followed_by_return_to_the_hot_branch(self):
        memory=corridor()
        mice=[{'id':'lead','position':[65,50],'hp':100,'facing':'left','speed':5,'pocket':{'cheese':0,'coins':0}},
              {'id':'follow','position':[70,50],'hp':100,'facing':'left','speed':5,'pocket':{'cheese':0,'coins':0}}]
        memory.prev_mouse_ids={'lead','follow'}
        frame={'roundId':'r','turnNo':20,'size':[101,101],'mice':mice,'cheese':[[69,50]],
               'cells':[list(p) for p in memory.known-memory.walls],'walls':[list(p) for p in memory.walls]}
        commands,_=plan_moves_with_paths(frame,memory)
        action=next(a for a in commands['mice'] if a['id']=='follow')
        self.assertEqual(action['path'],[[69,50]])
        objective=memory.squad_objectives['follow']
        self.assertEqual(objective['local']['type'],'loot')
        self.assertEqual(objective['local']['resume_target'],[65,50])
        for m in mice:
            a=next(a for a in commands['mice'] if a['id']==m['id'])
            if a.get('path'):m['position']=a['path'][-1]
        mice[1]['pocket']['cheese']=1
        frame.update(turnNo=21,cheese=[])
        commands,_=plan_moves_with_paths(frame,memory)
        self.assertNotIn('local',memory.squad_objectives['follow'])
        self.assertEqual(memory.squad_objectives['follow']['role'],'join_hot')
        self.assertTrue(next(a for a in commands['mice'] if a['id']=='follow').get('path'))


if __name__=='__main__':
    unittest.main()
