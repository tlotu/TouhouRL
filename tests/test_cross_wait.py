"""Exercise compact causal retry features and recording-balanced supervision."""
import unittest

import numpy as np

from scripts.collect_cross_wait import starts
from scripts.distill_cross_wait import compact, decision, fit, recording_rates, weights


class CrossWaitTests(unittest.TestCase):
    def test_compact_differences(self):
        a = dict(frame=4,action=0,inputs=[.8,1,2,.7,0,0,0,.5,0,0,0,0])
        b = dict(frame=12,action=3,inputs=[.9,0,0,.5,0,0,0,.3,0,0,0,0])
        np.testing.assert_allclose(compact(a,b),[.9,.1,.3,-.2,-.2,1,np.log(3)])
        np.testing.assert_array_equal(compact(a,b),compact(dict(a,frame=40),dict(b,frame=48)))
        self.assertIsNone(decision({},a,None))
        with self.assertRaises(ValueError):
            compact(b,a)

    def test_equal_mass_per_recording_within_sign(self):
        rows = [('a',1,0),('a',1,1),('b',1,0),('c',-1,-1),('a',-1,0)]
        np.testing.assert_allclose(weights(rows),[1/12,1/6,.25,.25,.25])
        with self.assertRaises(ValueError):
            weights(rows[:2])

    def test_training_filters(self):
        def root(g,delta,gain,cross=False,rejected=True):
            a = dict(frame=0,action=0,inputs=[.5]*12)
            b = dict(a,frame=4,inputs=[.1*gain]*12)
            return dict(group=g,cross=cross,rejected=rejected,first=a,
                        trials=[dict(delta=delta,gain=gain,next=b)])
        rows = [root('a',1,1),root('b',-1,-1),root('c',0,2,True),
                root('c',0,0),root('d',1,2,True,False)]
        self.assertEqual(fit(rows,'compact')['rows'],3)
        self.assertEqual(fit(rows,'compact_old')['rows'],2)
        self.assertEqual(fit(rows,'completion')['rows'],2)
        self.assertEqual(len(fit(rows,'compact')['coef']),7)

    def test_per_recording_rates(self):
        def row(group,sign,value):
            return dict(group=group,sign=sign,delta=sign,scores=dict(compact=value))
        rows = [row('a',-1,-1)]*3+[row('b',-1,1),row('a',1,1)]
        rates = recording_rates(rows,'compact')
        self.assertEqual(rates['delta_-1'],dict(groups=2,correct=3,trials=4,mean=.5))
        self.assertEqual(rates['sign_1']['mean'],1.)

    def test_only_calibrated_starts(self):
        ep = type('Recording',(),dict(end=500,priors={0,284,285,340,428,432,444,446}))
        self.assertEqual(starts(ep),[0,284,340,428,432,444])
