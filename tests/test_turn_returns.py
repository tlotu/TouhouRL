"""Check delay inference, causal inputs and trial pairing."""
import unittest

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.short_planner import VECTORS
from scripts.distill_turn_returns import inputs, mix, pair_key, returns
from scripts.replay_turn_delays import estimate, stream
from scripts.report_turn_returns import blocked


class TurnTests(unittest.TestCase):
    def test_transitions_use_actual_order_and_recent_motion(self):
        for previous,action in [(0,5),(4,5),(5,4),(1,3),(8,4)]:
            for d in (0,1):
                moves,_ = DirectionBuffer(previous,previous).advance(action,4,d)
                history = [dict(frame=0,request=previous),dict(frame=4,request=action,
                    start=[0,0],end=2*VECTORS[list(moves)].sum(axis=0))]
                result = estimate(history,2)
                self.assertEqual(result['evidence'],1)
                self.assertEqual(result['p1']>.5,bool(d))

    def test_no_evidence_keeps_equal_weights(self):
        self.assertEqual(estimate([],2),dict(p1=.5,evidence=0))
        self.assertEqual(estimate([dict(frame=f,request=3) for f in range(0,64,4)],2)['p1'],.5)
        self.assertIsNone(mix(None,.9))
        self.assertAlmostEqual(mix([1,-1],.9),-.8)

    def test_streams_are_reproducible_and_complementary(self):
        for profile in ('fixed','persistent','independent'):
            x = stream('recording',340,1031,0,profile)
            y = stream('recording',340,1031,1,profile)
            self.assertEqual(len(x),173)
            self.assertEqual(x,stream('recording',340,1031,0,profile))
            self.assertEqual(y,[1-i for i in x])
            self.assertEqual(any(x),profile!='fixed')

    def test_support_and_causal_features(self):
        row = dict(retry=dict(inputs=[0.]*12,action=4),obs=dict(motion=[0,.75],
            queue=[0,1,0,1,0,1,0,0],gaps=[0.]*5,leader=[0.]*5))
        self.assertEqual(pair_key(row),'5-4')
        np.testing.assert_array_equal(inputs(row),inputs(dict(row,current=1,future=[1],moves=[0,4])))
        self.assertFalse(blocked(dict(event=row,scores=dict(estimated=None)),'estimated'))
        self.assertFalse(blocked(dict(event=None),'stop'))

    def test_delay_reversal_remains_two_targets(self):
        y = returns(dict(trials=[dict(delta=1,gain=663),dict(delta=-1,gain=-663)]))
        self.assertGreater(y[0],1.)
        self.assertAlmostEqual(y[0],-y[1])
