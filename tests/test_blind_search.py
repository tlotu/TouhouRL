"""Check fallback scope, one-hold timing windows and relaxed verification."""
import unittest
from types import SimpleNamespace

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.audit_blind_search import coverage
from scripts.check_blind_depth import verify
from scripts.report_blind_search import alternatives, best, sequential


class SearchTests(unittest.TestCase):
    def test_early_window_excludes_the_failure(self):
        probes = []
        for lead,rank,end in [(0,1,120),(4,4,100),(8,2,80),(12,1,90)]:
            probes.append(dict(frame=40-lead,lead=lead,
                               offers=[dict(rank=rank,end=end,outcome='trace_end' if end==100 else 'no_verified_route')]))
        row = dict(probes=probes)
        self.assertFalse(alternatives(row,4,2))
        self.assertEqual(best(row,8,2)['end'],80)
        self.assertEqual(best(row,8,4)['end'],100)

    def test_sequential_fallback_stops_at_first_verified_direction(self):
        heads = dict(projection=[[0.]],offset=[0.],heads=[dict(coef=[[0.,0.]],intercept=[0.,0.])]*2)
        cls = sequential(dict(proposal=heads,student={}))
        env = cls.__new__(cls)
        env.position = np.array([20.,20.])
        env.scene = Scene(tuple(env.position),bounds=(0.,21.,0.,21.))
        env.belief = frozenset([DirectionBuffer()])
        env.buffer,env.fixed_delay,env.frame = DirectionBuffer(),0,0
        env.full_ranking = [3,5,1,7]
        details = {}
        choices,cost = env._search_pair([3,5],details)
        self.assertEqual(details['fallback'],[1])
        self.assertEqual(choices[0].route.actions[0],1)
        self.assertEqual(cost,12)
        self.assertEqual(coverage(env)['eight_frames'],verify(env,2.,False))
        env.full_ranking = [1,7,3,5]
        details = {}
        env._search_pair([1,7],details)
        self.assertNotIn('fallback',details)
