"""Check causal input changes, natural rejections and single retry limits."""
import unittest
from unittest.mock import patch

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.collect_wait_changes import starts
from scripts.distill_wait_changes import decision, features, include
from scripts.evaluate_wait_changes import policy


class ChangeTests(unittest.TestCase):
    def test_joint_input_is_time_translation_invariant(self):
        a = dict(frame=16,action=3,inputs=[.1]*12)
        b = dict(frame=28,action=5,inputs=[.4]*12)
        x = features(a,b)
        self.assertEqual(x.shape,(41,))
        np.testing.assert_allclose(x[24:36],.3)
        np.testing.assert_array_equal(x,features(dict(a,frame=64),dict(b,frame=76)))
        self.assertIsNone(decision({},a,None))
        with self.assertRaises(ValueError):
            features(b,a)

    def test_no_forced_rejections_in_primary(self):
        self.assertTrue(include(dict(rejected=True,new=False),'joint'))
        self.assertTrue(include(dict(rejected=True,new=True),'joint'))
        self.assertFalse(include(dict(rejected=False,new=False),'joint'))
        self.assertTrue(include(dict(rejected=False,new=False),'mixed'))

    def test_new_starts_are_disjoint_and_calibrated(self):
        ep = type('Recording',(),dict(end=800,priors=set(range(0,760,2))))
        a,b = set(starts(ep)),set(starts(ep,4))
        self.assertTrue(a and b)
        self.assertFalse(a & b)
        self.assertFalse((a|b) & {0,340})
        self.assertTrue((a|b)<=ep.priors)

    def test_joint_head_never_attempts_a_third_proposal(self):
        heads = dict(projection=[[0.]],offset=[0.],heads=[dict(coef=[[0.,0.]],intercept=[0.,0.])]*2)
        for initial,retry,expected in [(1.,1.,[0]),(-1.,1.,[8]),(-1.,-1.,[])]:
            cls = policy(dict(proposal=heads,student={}),None,.8,
                         dict(coef=[0.]*12,bias=initial),dict(coef=[0.]*41,bias=retry))
            env = cls.__new__(cls)
            env.scene = Scene((20.,20.),bounds=(0.,21.,0.,21.))
            env.belief = frozenset([DirectionBuffer()])
            env.full_ranking = [1,7,0,3,5]
            def alarm(env,*args):
                if env.frame!=4:
                    return dict(frame=env.frame,inputs=[0.]*12,risk=.9,action=0)
            attempts = []
            with patch('scripts.evaluate_wait_changes.event',side_effect=alarm):
                for frame in range(0,20,4):
                    env.frame = frame
                    d = {}
                    _,count = env._search_pair([1,7],d)
                    self.assertLessEqual(count,20)
                    if 'intervention' in d:
                        attempts.append(frame)
            self.assertEqual(attempts,expected)
            self.assertEqual(env.predictions,1 if initial>0 else 3)
