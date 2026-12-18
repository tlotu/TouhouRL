"""Check paired delay trials and training-only ranking."""
import unittest

import numpy as np

from scripts.audit_robust_turns import schedules, stats
from scripts.distill_robust_turns import choose, fit, held_out, targets
from scripts.label_robust_turns import FUTURES, inputs


class RobustTests(unittest.TestCase):
    def test_schedules(self):
        seen = set()
        for phase,n in [('probe',32),('test',64)]:
            trials = schedules('group',1031,phase)
            self.assertEqual(len(trials),n)
            self.assertEqual(trials,schedules('group',1031,phase))
            for k,v in trials.items():
                self.assertEqual(len(v),258)
                self.assertNotIn(tuple(v),seen)
                seen.add(tuple(v))
                if k.endswith('0'):
                    self.assertEqual(trials[k[:-1]+'1'],[1-x for x in v])

    def test_summary_checks(self):
        row = dict(phase='test',name='a',end=368,outcome='no_verified_route',peak=50,contact=False)
        self.assertEqual(stats([row],1031)['worst_loss'],663)
        for rows in ([row,row],[dict(row,peak=51)],[dict(row,outcome='trace_end')]):
            with self.assertRaises(ValueError):
                stats(rows,1031)

    def data(self):
        top = [5,4,0,1,6]
        root = dict(group='g',retry=dict(action=4,frame=4),trials=[dict(moves=[5,5])]*2)
        trials = [dict(family=p,initial=d,outcomes={
            '5':dict(end=8,outcome='no_verified_route',peak=20),
            '0':dict(end=20,outcome='trace_end',peak=20)}) for p in FUTURES for d in (0,1)]
        return dict(top=top,end=20,root=root,trials=trials,inputs=inputs(np.eye(9),top,4).tolist())

    def test_labels_and_margin(self):
        d = self.data()
        labels = targets(d)
        self.assertAlmostEqual(labels[0]['value'],1.4)
        self.assertAlmostEqual(labels[5]['value'],.1)
        self.assertEqual(choose(np.zeros(11),d['top'],d['inputs'],4),4)
        result = held_out(d,fit([d]))
        self.assertEqual((result['before'],result['after']),(5,0))
        self.assertEqual((result['old'],result['new']),(0,6))

    def test_incomplete_labels(self):
        d = self.data()
        del d['trials'][0]['outcomes']['5']
        with self.assertRaises(ValueError):
            fit([d])
        with self.assertRaises(ValueError):
            targets(dict(d,trials=d['trials'][:-1]))
