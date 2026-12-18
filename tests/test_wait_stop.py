"""Check weighting and one-shot wait decisions."""
import unittest
from unittest.mock import patch

from scripts.distill_wait_stop import decide, fit, gate_class


class Proposal:
    stage = 0
    coef = True
    frame = 0

    def _select(self,geometry,details):
        if self.coef is None:
            return 0
        details.update(changed=True,context=[0.,1.,2.],scores=[0.3,0.4],proposed=3)
        return 3


class WaitStopTests(unittest.TestCase):
    def test_ties_have_no_vote_and_protection_changes_loss_weight(self):
        event = dict(action=3,inputs=[0.,0.,0.],scores=[1.,1.])
        roots = [dict(group=i,proposal=event,trials=[dict(gain=g,completed=g,next=event)])
                 for i,g in enumerate([-1,1])]
        equal = fit(roots,'first_equal')
        safe = fit(roots,'first_safe')
        self.assertEqual(equal['positive_mass'],0.5)
        self.assertAlmostEqual(safe['positive_mass'],1/3)
        self.assertEqual(decide(safe,event)['choice'],'stop')
        roots.append(dict(group=2,proposal=None,trials=[dict(gain=0,completed=0,next=None)]))
        self.assertEqual(fit(roots,'first_safe'),safe)

    def test_skip_does_not_consume_a_correction(self):
        for stage in ('first','next','history'):
            for allow in (True,False):
                with self.subTest(stage=stage,allow=allow):
                    seen = []
                    model = dict(coef=[0.]*(12 if stage=='history' else 6),bias=1. if allow else -1.)
                    with patch('scripts.distill_wait_stop.selector',return_value=Proposal):
                        guard = gate_class(None,stage+'_safe',model,seen)()
                    pair = {0:(1,1),3:(0,0)}
                    self.assertEqual(guard._select(pair,{}),0)
                    self.assertEqual(guard.stage,0)
                    self.assertEqual(len(seen),int(stage=='first'))
                    guard.frame += 4
                    self.assertEqual(guard._select(pair,{}),3 if allow else 0)
                    if not allow:
                        self.assertEqual(guard._select(pair,{}),0)
                    self.assertEqual(len(seen),1)
                    if stage=='history':
                        self.assertEqual(seen[0]['event']['previous'],[1.,0.,1.,2.,0.3,0.4])
