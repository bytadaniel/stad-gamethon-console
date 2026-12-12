import json
import unittest

from .memory import MapMemory
from .squad import plan_squad
from .planner import plan_moves_with_paths


def branching():
    memory = MapMemory()
    memory.arena_w = memory.arena_h = 101
    memory.exit_center = (50,50)
    memory.turn = 100
    memory.known = {(x,50) for x in range(60,71)} | {(65,y) for y in range(40,61)} | {(70,y) for y in range(47,54)}
    memory.frontiers = {(60,50),(65,40),(65,60)}
    mice = [{'id':f'm{i}','position':[70,47+i],'hp':100,'speed':5,'facing':'left'} for i in range(7)]
    return memory,mice


class SquadTests(unittest.TestCase):
    def test_disconnected_healthy_mouse_cannot_reserve_local_scout_job(self):
        memory,mice=branching()
        mice=mice[:2]
        for m in mice:
            m['hp']=50
        remote={'id':'remote','position':[90,10],'hp':100,'facing':'left','equipment':{'cap':1}}
        mice.append(remote)
        memory.known.add((90,10))
        orders=plan_squad(mice,memory,set(),set())
        self.assertNotIn('remote',memory.squad_state['assignments'])
        self.assertEqual(orders['remote'].role,'connect')
        self.assertTrue(any(orders[m['id']].role=='scout' and orders[m['id']].path for m in mice[:2]))
        # A persisted bad assignment from the previous version is released
        # immediately and can be taken by a mouse that really reaches it.
        memory.squad_state['assignments']={'remote':{'target':[60,50],'since':memory.turn}}
        memory.squad_state.pop('version')
        memory.squad_state['rejected']=[[[60,50],memory.turn+40]]
        orders=plan_squad(mice,memory,set(),set())
        self.assertNotIn('remote',memory.squad_state['assignments'])
        self.assertTrue(any(o.role=='scout' and o.target==(60,50) for o in orders.values()))

    def test_stalled_scout_is_replaced_without_banning_passage(self):
        memory,mice=branching()
        plan_squad(mice,memory,set(),set())
        memory.squad_state['assignments']={'m0':{'target':[60,50],'since':memory.turn-16,
                                                'best_distance':13,'progress_turn':memory.turn-16}}
        plan_squad(mice,memory,set(),set())
        self.assertNotEqual(memory.squad_state['assignments'].get('m0',{}).get('target'),[60,50])
        self.assertIn([60,50],[a['target'] for a in memory.squad_state['assignments'].values()])
        self.assertNotIn([60,50],[r[0] for r in memory.squad_state['rejected']])
        self.assertIn(['m0',[60,50],memory.turn+16],memory.squad_state['failed_scouts'])

    def test_long_running_scout_keeps_job_while_making_progress(self):
        memory,mice=branching()
        plan_squad(mice,memory,set(),set())
        memory.squad_state['assignments']={'m0':{'target':[60,50],'since':memory.turn-16,
                                                'best_distance':13,'progress_turn':memory.turn-16}}
        mice[0]['position']=[69,50]
        plan_squad(mice,memory,set(),set())
        self.assertEqual(memory.squad_state['assignments']['m0']['target'],[60,50])
        self.assertEqual(memory.squad_state['assignments']['m0']['progress_turn'],memory.turn)

    def test_seven_mice_assign_distinct_branches_not_neighboring_frontiers(self):
        memory,mice = branching()
        memory.known.add((65,39)); memory.frontiers.add((65,39))
        orders = plan_squad(mice,memory,set(),set())
        scouts = [o for o in orders.values() if o.role=='scout']
        self.assertEqual(len(scouts),3)
        self.assertEqual(len({o.target for o in scouts}),3)
        self.assertEqual(memory.squad_state['phase'],'search')
        self.assertEqual(len(orders),7)

    def test_confirmed_breakthrough_retargets_every_survivor(self):
        memory,mice = branching()
        plan_squad(mice,memory,set(),set())
        memory.known.update((x,50) for x in range(54,60))
        memory.frontiers.add((54,50)); memory.turn += 1
        orders = plan_squad(mice,memory,set(),set())
        self.assertEqual(memory.squad_state['phase'],'advance')
        self.assertEqual({o.target for o in orders.values()},{(54,50)})
        self.assertEqual(memory.squad_state['assignments'],{})

    def test_new_pit_cancels_passage_and_dead_scout_assignment_is_removed(self):
        memory,mice = branching()
        plan_squad(mice,memory,set(),set())
        gone = next(iter(memory.squad_state['assignments']))
        mice = [m for m in mice if m['id']!=gone]
        plan_squad(mice,memory,set(),set())
        self.assertNotIn(gone,memory.squad_state['assignments'])
        memory.known.update((x,50) for x in range(54,60)); memory.frontiers.add((54,50))
        plan_squad(mice,memory,set(),set())
        memory.pits.add((54,50)); memory.turn += 1
        orders = plan_squad(mice,memory,set(),set())
        self.assertTrue(all(o.target!=(54,50) and (54,50) not in o.path for o in orders.values()))

    def test_full_respawn_resets_tactics_but_keeps_map_and_snapshot_keeps_goals(self):
        memory,mice = branching()
        plan_squad(mice,memory,set(),set())
        restored = MapMemory()
        self.assertTrue(restored.load_snapshot(json.loads(json.dumps(memory.to_snapshot('r')))))
        self.assertEqual(restored.squad_state,memory.squad_state)
        self.assertEqual(restored.squad_objectives,memory.squad_objectives)
        new = [{**m,'id':'new'+m['id']} for m in mice]
        plan_squad(new,restored,set(),set())
        self.assertEqual(set(restored.squad_state['members']),{m['id'] for m in new})
        self.assertEqual(restored.known,memory.known)

    def test_empty_local_sector_moves_group_along_known_detour(self):
        memory=MapMemory()
        memory.arena_w=memory.arena_h=201
        memory.exit_center=(50,50)
        memory.turn=100
        memory.known={(80,y) for y in range(50,131)}
        memory.walls={(x,y) for x in (79,81) for y in range(49,130)}|{(80,49)}
        memory.known.update(memory.walls)
        memory.frontiers={(80,130)}
        mice=[{'id':f'm{i}','position':[80,50+i],'hp':100,'facing':'down'} for i in range(7)]
        orders=plan_squad(mice,memory,set(),set())
        self.assertEqual(memory.squad_state['reason'],'next_search_sector')
        self.assertEqual(memory.squad_state['phase'],'advance')
        self.assertEqual(len({o.target for o in orders.values()}),1)
        self.assertTrue(all(o.path for o in orders.values()))

    def test_seven_mice_all_evacuate_through_a_shared_ring_gate(self):
        walls = {(x,y) for x in range(7,14) for y in range(7,14) if x in (7,13) or y in (7,13)}-{(10,13)}
        floor = {(x,y) for x in range(21) for y in range(21)}-walls
        mice = [{'id':f'm{i}','position':[16+i%2,7+i//2],'facing':'left','hp':100,'speed':5} for i in range(7)]
        memory = MapMemory()
        evacuated = set()
        for turn in range(100,145):
            state = {'roundId':'ring','turnNo':turn,'size':[21,21],
                     'cells':[list(p) for p in floor],'walls':[list(p) for p in walls],
                     'evacuationCells':[[10,10]],'mice':mice}
            commands,_ = plan_moves_with_paths(state,memory)
            actions = {a['id']:a for a in commands['mice']}
            final = []
            for m in mice:
                path = actions.get(m['id'],{}).get('path',[])
                previous = m['position']
                for p in path:
                    self.assertIn(tuple(p),floor)
                    self.assertEqual(sum(abs(a-b) for a,b in zip(previous,p)),1)
                    previous=p
                if path:
                    m={**m,'position':path[-1]}
                final.append(m)
            self.assertEqual(len({tuple(m['position']) for m in final}),len(final),'final-cell collision')
            for m in final:
                if m['position']==[10,10]:
                    evacuated.add(m['id'])
            mice = [m for m in final if m['id'] not in evacuated]
            if not mice:
                break
        self.assertEqual(len(evacuated),7)


if __name__ == '__main__':
    unittest.main()
