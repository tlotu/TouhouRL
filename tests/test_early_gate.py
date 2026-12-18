"""Tests for the one-shot pre-search admission decision."""
import unittest
from unittest.mock import patch

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.audit_early_gate import frontier
from scripts.distill_early_gate import features, fit, samples, score, signed
from scripts.evaluate_early_gate import gated_policy
from scripts.report_early_gate import metrics


class AdmissionTests(unittest.TestCase):
    def test_threshold_cannot_split_equal_scores(self):
        events = [dict(scores=dict(paired=s),delta=d) for s,d in
                  ((.9,1),(.6,-1),(.6,1),(.6,-1),(.2,1))]
        self.assertEqual(frontier(events),{0:1,2:3})

    def test_keep_consumes_the_proposal_and_keeps_the_original_pair(self):
        heads = dict(projection=[[0.]],offset=[0.],heads=[dict(coef=[[0.,0.]],intercept=[0.,0.])]*2)
        cls = gated_policy(dict(proposal=heads,student={}),None,.8,dict(coef=[0.]*12,bias=-1.))
        env = cls.__new__(cls)
        env.scene = Scene((20.,20.),bounds=(0.,21.,0.,21.))
        env.belief = frozenset([DirectionBuffer()])
        env.full_ranking = [1,7,0,3,5]
        env.student_input = np.zeros((9,36),dtype=np.float32)
        with patch('scripts.evaluate_early_gate.predict',return_value=(.95,0)) as predict:
            for frame in (0,4):
                env.frame = frame
                details = {}
                choices,checked = env._search_pair([1,7],details)
                self.assertIn(choices[0].route.actions[0],[1,7])
                self.assertLessEqual(checked,20)
                self.assertNotIn('intervention',details)
        self.assertEqual(env.gate_event['frame'],0)
        self.assertEqual(predict.call_count,1)

    def test_gate_inputs_are_available_before_verification(self):
        x = np.zeros((9,36),dtype=np.float32)
        x[3,15] = .25
        inputs = features(x,[1,5,3],3,.9)
        self.assertEqual(inputs.shape,(12,))
        self.assertEqual(inputs[7],.25)
        self.assertEqual(inputs[1],2)

    def test_delay_conflict_and_tie(self):
        states = [dict(group='A',inputs=[1.],observed={0},
                       trials=[dict(delta=1,gain=4),dict(delta=-1,gain=-8)]),
                  dict(group='B',inputs=[-1.],observed={1},
                       trials=[dict(delta=0,gain=0),dict(delta=0,gain=-4)])]
        self.assertEqual(signed(states[1]['trials'][0]),0)
        self.assertEqual(len(samples(states,'paired')),3)
        self.assertEqual(len(samples(states,'observed')),2)
        model = fit(states,'observed')
        self.assertGreater(score(model,[1.]),0)
        self.assertLess(score(model,[-1.]),0)

    def test_avoided_loss_and_forfeited_rescue_are_distinct(self):
        done = dict(end=40,frames=40,outcome='trace_end',decisions=10,edges=200,peak=20,margin_contact=None)
        fail = dict(done,end=36,frames=36,outcome='no_verified_route')
        cases = [dict(group='A',base=b,allow=a,proposal=True,scores=dict(paired=-1))
                 for b,a in ((done,fail),(fail,done))]
        m = metrics(cases,'paired')
        self.assertEqual((m['protected'],m['forfeited'],m['lost'],m['rescued']),(1,1,0,0))
