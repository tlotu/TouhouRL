"""Verify preventive labeling, action masking, and the unchanged search cap."""
import unittest
from types import SimpleNamespace

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.distill_early_route import PreventiveStudent, predict, target
from scripts.label_early_route import check, imminent, intervene, reorder


class EarlyRouteTests(unittest.TestCase):
    def test_target_excludes_terminal_and_completed_states(self):
        self.assertTrue(imminent(76,100,'no_verified_route'))
        self.assertTrue(imminent(96,100,'no_verified_route'))
        self.assertFalse(imminent(72,100,'no_verified_route'))
        self.assertFalse(imminent(100,100,'no_verified_route'))
        self.assertFalse(imminent(96,100,'trace_end'))

    def test_proposal_preserves_first_and_tail_order(self):
        original = [0,3,6,1,4,7,8]
        self.assertEqual(reorder(original,4),[0,4,3,6,1])
        self.assertEqual(reorder(original,0),original[:5])
        self.assertEqual(reorder(original,3),original[:5])
        with self.assertRaises(ValueError):
            reorder(original,7)

    def test_failed_pair_falls_back_to_displaced_candidate(self):
        env = SimpleNamespace(full_ranking=[3,1,5,7,0,8],belief=frozenset([DirectionBuffer()]),
                              scene=Scene((20.,20.),bounds=(0.,21.,0.,21.)))
        details = dict(shortlist=[3,1])
        choices,details['checked'] = intervene(env,5,details)
        self.assertEqual(details['tested_pair'],[3,5])
        self.assertEqual(details['fallback'],[1,7,0])
        self.assertEqual(choices[0].route.actions[0],1)
        check(details)
        details['checked'] = 51
        with self.assertRaises(ValueError):
            check(details)

    def test_non_improving_offers_retain_original(self):
        data = dict(original=2,offers=[dict(action=7,end=100,outcome='no_verified_route')])
        y,_ = target(data,100)
        self.assertEqual(y[2],1.)
        data['offers'].extend([dict(action=1,end=132,outcome='no_verified_route'),
                               dict(action=4,end=148,outcome='trace_end')])
        y,_ = target(data,100)
        self.assertGreater(y[4],y[1])
        self.assertEqual(y[2],0.)
        self.assertAlmostEqual(float(y.sum()),1.)

    def test_student_cannot_propose_an_ineligible_direction(self):
        model = PreventiveStudent(8).eval()
        score,action = predict(model,np.zeros((9,36),np.float32),[7])
        self.assertEqual(action,7)
        self.assertTrue(0<=score<=1)
