"""Check conditional training labels and loss accounting."""
import unittest
from types import SimpleNamespace

from scripts.distill_reopen_wait import fit, target
from scripts.evaluate_reopen_wait import verify
from scripts.label_reopen_wait import relabel
from scripts.report_reopen_wait import bounds


class ReopenTests(unittest.TestCase):
    def test_terminal_alarm_is_not_an_executable_stop(self):
        env = SimpleNamespace(initial=dict(frame=340),retry=None,choices=[],wait_score=-1.,
                              exception=1.,exception_ms=.01,predictions=1)
        end = dict(end=340,frames=0,outcome='no_verified_route',decisions=1,edges=20,
                   peak=20,margin_contact=None)
        prior = dict(rejected=False,scores={},actions=[],stop=end)
        trial = dict(end,actions=[])
        old = dict(actions=[],proposal=None)
        result = verify(env,trial,old,prior,{})
        self.assertFalse(result['eligible'] or result['reopened'])
        self.assertEqual(result['extra'],0)
        env.choices = [1]
        with self.assertRaises(ValueError):
            verify(env,trial,old,prior,{})

    def test_completion_loss_overrides_conflicting_label(self):
        self.assertEqual(target([dict(delta=1),dict(delta=-1)]),-1)
        self.assertEqual(target([dict(delta=1),dict(delta=0)]),1)
        self.assertEqual(target([dict(delta=0),dict(delta=0)]),0)

    def test_training_rejects_positive_first_decision(self):
        with self.assertRaisesRegex(ValueError,'Non-stop'):
            fit([dict(rejected=True,value=.01)],'reopen')

    def test_missing_next_cannot_change_outcome(self):
        with self.assertRaises(ValueError):
            relabel(dict(stop=dict(end=4,outcome='trace_end'),wait=dict(end=0,outcome='no_verified_route'),
                         gain=-4,delta=-1,next=None))

    def test_equal_scores_cannot_split_rescue_and_loss(self):
        rows = [dict(scores=dict(reopen=.5),prior=d,delta=d) for d in (-1,1)]
        report = bounds(rows,'reopen')
        self.assertEqual(report['max_new_preserving_five'],0)
        self.assertEqual(report['max_net'],0)
