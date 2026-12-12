import json
from pathlib import Path
import tempfile
import unittest
import random

from .knowledge import MapHistory, corridor_graph
from .visualizer import FrameIndexCache


class KnowledgeTests(unittest.TestCase):
    def test_round50_map_retains_all_observed_connections(self):
        path=Path(__file__).parents[2]/'bots/datsescape/bytadaniel_cp_2/fixtures/round50.json'
        fixture=json.loads(path.read_text())
        expand=lambda rows:{(x,y) for y,a,b in rows for x in range(a,b+1)}
        self.assert_topology_preserves_connectivity(expand(fixture['floor_rows']),expand(fixture['wall_rows']),fixture['size'])

    def assert_topology_preserves_connectivity(self,floor,walls,size=None):
        topology=corridor_graph(floor,walls,size or [30,30])
        physical={};group=0
        for start in sorted(floor):
            if start in physical:continue
            pending=[start];physical[start]=group
            while pending:
                x,y=pending.pop()
                for q in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if q in floor and q not in physical:
                        physical[q]=group;pending.append(q)
            group+=1
        adjacency={}
        for edge in topology['edges']:
            self.assertIn(edge['kind'],('known','dead_end','unexplored'))
            points=[tuple(p) for p in edge['points']]
            for p in points:
                self.assertIn(p,floor);adjacency.setdefault(p,set())
                self.assertEqual(physical[p],edge['component'])
            for a,b in zip(points,points[1:]):
                self.assertEqual(abs(a[0]-b[0])+abs(a[1]-b[1]),1)
                adjacency[a].add(b);adjacency[b].add(a)
        seen=set();represented=[]
        for start in adjacency:
            if start in seen:continue
            pending=[start];seen.add(start);represented.append(physical[start])
            while pending:
                for p in adjacency[pending.pop()]:
                    if p not in seen:seen.add(p);pending.append(p)
        self.assertEqual(sorted(represented),list(range(group)))
        self.assertEqual(topology['components'],group)

    def test_skeleton_preserves_every_component_on_irregular_and_tiny_maps(self):
        for seed in range(60):
            rng=random.Random(seed)
            floor={(x,y) for x in range(2,18) for y in range(2,18) if rng.random()<0.68}
            walls={(x,y) for x in range(1,19) for y in range(1,19)}-floor
            self.assert_topology_preserves_connectivity(floor,walls)
        self.assert_topology_preserves_connectivity({(2,2),(2,3),(3,2),(3,3),(9,9)},set())

    def test_side_opening_in_a_wide_room_is_researchable(self):
        floor={(x,y) for x in range(3,18) for y in range(4,9)}
        walls={(x,y) for x in range(2,19) for y in range(3,10)}-floor-{(10,3)}
        topology=corridor_graph(floor,walls,[30,30])
        self.assertGreater(topology['counts']['unexplored'],0)
        self.assert_topology_preserves_connectivity(floor,walls)

    def test_confirmed_footsteps_join_observations_without_using_future_or_failed_plans(self):
        history=MapHistory()
        history.observe({'roundId':'r','turnNo':1,'cells':[[1,1],[4,1]],
                         'mice':[{'id':'m','position':[1,1]}],
                         'bot_command':{'mice':[{'id':'m','path':[[2,1],[3,1],[4,1]]}]}},0)
        history.observe({'roundId':'r','turnNo':2,'cells':[],
                         'mice':[{'id':'m','position':[4,1]}],
                         'moves':[{'mouseId':'m','steps':3}]},1)
        self.assertEqual(history.view(0)['passage_topology']['components'],2)
        self.assertEqual(history.view(1)['passage_topology']['components'],1)
        rejected=MapHistory()
        rejected.observe({'roundId':'r','turnNo':1,'cells':[[1,1],[4,1]],
                          'bot_command_accepted':False,
                          'bot_command':{'mice':[{'id':'m','path':[[2,1],[3,1],[4,1]]}]}},0)
        rejected.observe({'roundId':'r','turnNo':2,'moves':[{'mouseId':'m','steps':3}]},1)
        self.assertEqual(rejected.view(1)['passage_topology']['components'],2)

    def test_loot_persists_in_fog_and_visible_empty_cell_clears_without_future_leak(self):
        history=MapHistory()
        history.observe({'roundId':'r','turnNo':1,'cells':[[1,1]],'coins':[[1,1,3]]},0)
        history.observe({'roundId':'r','turnNo':2,'cells':[[2,2]]},1)
        remembered=history.view(1)['remembered_loot']
        self.assertEqual(len(remembered),1)
        self.assertEqual(remembered[0]['amount'],3)
        self.assertFalse(remembered[0]['visible'])
        history.observe({'roundId':'r','turnNo':3,'cells':[[1,1]]},2)
        self.assertEqual(history.view(2)['remembered_loot'],[])
        self.assertTrue(history.view(0)['remembered_loot'][0]['visible'])
        self.assertNotIn([2,2],history.view(0)['explored_cells'])

    def test_bag_contents_update_and_rounds_do_not_share_memories(self):
        history=MapHistory()
        for i,coins in enumerate([3,1]):
            history.observe({'roundId':'r','turnNo':i,'cells':[[1,1]],
                             'bags':[{'position':[1,1],'coins':coins,'boots':1}]},i)
        self.assertEqual(history.view(0)['remembered_loot'][0]['details']['coins'],3)
        self.assertEqual(history.view(1)['remembered_loot'][0]['details']['coins'],1)
        history.observe({'roundId':'other','cells':[[8,8]]},2)
        self.assertEqual(history.view(2)['remembered_loot'],[])
        self.assertEqual(history.view(2)['explored_cells'],[[8,8]])

    def test_two_cell_wide_corridor_has_axis_and_changes_from_closed_to_unexplored(self):
        floor={(x,y) for x in range(3,14) for y in (5,6)}
        walls={(x,y) for x in range(2,15) for y in range(4,8)}-floor
        closed=corridor_graph(floor,walls,[20,20])
        self.assertGreater(closed['counts']['dead_end'],0)
        self.assertEqual(closed['counts']['unexplored'],0)
        opened=corridor_graph(floor,walls-{(14,5),(14,6)},[20,20])
        self.assertGreater(opened['counts']['unexplored'],0)

    def test_closed_loop_is_not_a_dead_end(self):
        floor={(x,y) for x in range(3,14) for y in range(3,14)
               if x in (3,4,12,13) or y in (3,4,12,13)}
        walls={(x,y) for x in range(2,15) for y in range(2,15)}-floor
        topology=corridor_graph(floor,walls,[20,20])
        self.assertGreater(len(topology['edges']),0)
        self.assertEqual(topology['counts']['dead_end'],0)
        self.assertEqual(topology['counts']['unexplored'],0)

    def test_index_cache_supports_append_and_timeline_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'round.jsonl'
            first={'roundId':'r','turnNo':1,'size':[21,21],'cells':[[2,2]],'caps':[[2,2]],
                   'bot_squad':{'phase':'search'},'bot_objectives':{'m':{'target':[2,2]}}}
            path.write_text(json.dumps(first)+'\n')
            cache=FrameIndexCache()
            initial=cache.get_frame(path,0)['frame']
            self.assertEqual(initial['remembered_loot'][0]['kind'],'caps')
            with path.open('a') as f:
                f.write(json.dumps({'roundId':'r','turnNo':2,'size':[21,21],'cells':[[3,3]]})+'\n')
            latest=cache.get_frame(path,-1)['frame']
            self.assertFalse(latest['remembered_loot'][0]['visible'])
            old=cache.get_frame(path,0)['frame']
            self.assertTrue(old['remembered_loot'][0]['visible'])
            self.assertEqual(old['bot_squad']['phase'],'search')
            self.assertIn('passage_topology',old)


if __name__=='__main__':
    unittest.main()
