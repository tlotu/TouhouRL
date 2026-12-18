"""Exercise conditional search bounds and path accounting."""
import unittest
from unittest.mock import patch

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.budget_fallback import search_ranked
from scripts.profile_sequential_search import profiled
from scripts.report_sequential_search import limited, stats
from scripts.sequential_shadow import SequentialShadow


def empty_models():
    heads = dict(projection=[[0.]],offset=[0.],heads=[dict(coef=[[0.,0.]],intercept=[0.,0.])]*2)
    return dict(proposal=heads,student={})


class FallbackTests(unittest.TestCase):
    def test_episode_limit_is_independent_of_rank_cap(self):
        cls = profiled(empty_models(),3,5)
        env = cls.__new__(cls)
        env.scene,env.belief,env.limit = None,None,996
        env.full_ranking = list(range(9))
        details = {}
        with patch('scripts.budget_fallback.small_search',side_effect=[((),20),((),30)]) as search:
            choices, count = env._search_pair([0,1],details)
        self.assertFalse(choices)
        self.assertEqual(count,50)
        self.assertEqual(search.call_count,2)
        self.assertEqual(details['fallback'],[2,3,4])
        self.assertEqual(env.limit,996)

    def test_shadow_clears_history_and_resets_gate_per_episode(self):
        shadow = SequentialShadow(empty_models())
        shadow.gate.skipped = True
        shadow.gate.stage = 1
        shadow.gate.audit = [dict(frame=4)]
        scene = Scene((20.,20.), bounds=(0.,21.,0.,21.))
        choices, _, log = shadow(scene, frozenset([DirectionBuffer()]), [3,5,1,7], 16, None, None)
        self.assertEqual(choices[0].route.actions[0],1)
        self.assertEqual(log['fallback'],[1])
        self.assertEqual(log['changes'],1)
        self.assertEqual([d['frame'] for d in shadow.gate.audit],[16])
        shadow.reset()
        self.assertFalse(shadow.gate.skipped)
        self.assertFalse(shadow.gate.audit)
        self.assertEqual(shadow.gate.stage,0)

    def test_batch_shadow_logs_full_ranking_but_checks_only_five(self):
        shadow = SequentialShadow(empty_models(),'batch-five')
        scene = Scene((20.,20.), bounds=(0.,21.,0.,21.))
        ranking = [3,5,1,7,0,2,4,6,8]
        choices, count, log = shadow(scene, frozenset([DirectionBuffer()]), ranking, 0, None, None)
        self.assertEqual(choices[0].route.actions[0],1)
        self.assertEqual(log['ranking'],ranking)
        self.assertEqual(log['fallback'],[1,7,0])
        self.assertLessEqual(count,50)

    def test_first_success_has_the_same_geometry_in_all_batch_sizes(self):
        scene = Scene((20.,20.), bounds=(0.,21.,0.,21.))
        belief = frozenset([DirectionBuffer()])
        seen = []
        for chunk in [0,1,2,7]:
            details = {}
            def select(g):
                seen.append(g)
                return next(iter(g))
            choices, count = search_ranked(scene, belief, [3,5,1,7], select, details, chunk)
            if not chunk:
                self.assertFalse(choices)
                self.assertNotIn('fallback',details)
                continue
            self.assertEqual(choices[0].route.actions[0],1)
            self.assertEqual(details['fallback'],[1] if chunk==1 else [1,7])
            self.assertEqual(set(seen[-1]),{1})
            self.assertEqual(seen[0],seen[-1])
            self.assertLessEqual(count,10*(2+len(details['fallback'])))
        self.assertEqual(len(seen),3)

    def test_verified_pair_keeps_selector_and_stops(self):
        details = {}
        choices, n = search_ranked(Scene((20.,20.)), frozenset([DirectionBuffer()]),
                                   [0,3,5], lambda g:3, details)
        self.assertEqual(choices[0].route.actions[0],3)
        self.assertEqual(n,20)
        self.assertNotIn('fallback',details)

    def test_all_rejected_without_rechecking(self):
        for width in [1,2,7]:
            visits = []
            def reject(scene, belief, group, depth, **options):
                visits.extend(group)
                self.assertEqual(depth,2)
                return (), 10*len(group)
            with patch('scripts.budget_fallback.small_search',reject):
                choices,n = search_ranked(None,None,list(range(9)),None,{},width)
            self.assertFalse(choices)
            self.assertEqual(visits,list(range(9)))
            self.assertEqual(n,90)
        with self.assertRaises(ValueError):
            search_ranked(None,None,[1,2,1],None,{})

    def test_caps_stop_at_first_unavailable_rank(self):
        seq = dict(frames=80, outcome='trace_end', fallback=[
            dict(frame=344,tested=[1]), dict(frame=368,tested=[1,2,3])])
        row = dict(start=340,sequential=seq)
        self.assertEqual(limited(row,2),(4,False))
        self.assertEqual(limited(row,4),(28,False))
        self.assertEqual(limited(row,5),(80,True))
        self.assertEqual(stats([1000/60,17])['over_frame'],1)
