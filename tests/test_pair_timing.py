"""Test wait, stop and intervention timing on minimal decision trees."""
import unittest

from scripts.report_pair_timing import evaluate, grouped


def leaf(frame,done=False):
    return (dict(end=frame,outcome='trace_end' if done else 'no_verified_route'),())


def proposal(frame,head,after):
    return dict(frame=frame,head=head,original=0,action=3,after=after)


class TimingTests(unittest.TestCase):
    def test_wait_keeps_first_stage_and_allows_optional_second(self):
        next_stage = (leaf(50)[0],(proposal(16,1,leaf(40)),proposal(24,1,leaf(100,True))))
        tree = (leaf(30)[0],(proposal(4,0,leaf(20)),proposal(12,0,next_stage)))
        ref = dict(parent=leaf(30)[0],heads=leaf(20)[0],reject=leaf(20)[0],audit={'reject':dict(changes=[])})
        result = evaluate(tree,ref)
        self.assertEqual(result['stop']['end'],30)
        self.assertEqual(result['now']['end'],20)
        self.assertEqual(result['wait']['end'],40)
        self.assertEqual(result['once']['end'],40)
        self.assertEqual(result['second_optional']['end'],50)
        self.assertEqual([c['frame'] for c in result['both_timing']['changes']],[12,24])

    def test_wait_without_another_offer_preserves_parent(self):
        tree = (leaf(80,True)[0],(proposal(20,0,leaf(40)),))
        ref = dict(parent=tree[0],heads=leaf(40)[0],reject=tree[0],audit={'reject':dict(changes=[])})
        result = evaluate(tree,ref)
        self.assertEqual(result['wait'],result['stop'])
        self.assertEqual(result['both_timing']['changes'],[])

    def test_shared_state_cannot_choose_by_hidden_delay(self):
        root = dict(original=0,inputs=[0.,1.])
        rows = [dict(root=root,start=0,stop=leaf(20)[0],now=leaf(a,a==100)[0],wait=leaf(b,b==100)[0])
                for a,b in [(100,30),(40,100)]]
        limit = grouped(rows)
        self.assertEqual(limit['frames'],140)
        self.assertEqual(limit['complete'],1)
