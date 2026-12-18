"""Check the retry budget, timing labels and paired rescue accounting."""
import unittest
from unittest.mock import patch

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene
from scripts.evaluate_preventive_wait import policy
from scripts.label_preventive_wait import compare
from scripts.report_preventive_wait import metrics


class WaitTests(unittest.TestCase):
    def replay(self,gate,head,override=None,veto=None,rerank=None,expected=0):
        heads = dict(projection=[[0.]],offset=[0.],heads=[dict(coef=[[0.,0.]],intercept=[0.,0.])]*2)
        cls = policy(dict(proposal=heads,student={}),None,.8,
                     dict(coef=[0.],bias=gate),dict(coef=[0.],bias=head),override,veto,rerank)
        env = cls.__new__(cls)
        env.scene = Scene((20.,20.),bounds=(0.,21.,0.,21.))
        env.belief = frozenset([DirectionBuffer()])
        env.full_ranking = [1,7,0,3,5]
        def offer(env,*args):
            if env.frame!=4:
                return dict(frame=env.frame,inputs=[1.],risk=.9,action=0)
        attempts = []
        with patch('scripts.evaluate_preventive_wait.event',side_effect=offer) as predictor:
            for frame in range(0,20,4):
                env.frame = frame
                details = {}
                choices,count = env._search_pair([1,7],details)
                self.assertLessEqual(count,20)
                if 'intervention' in details:
                    self.assertEqual(choices[0].route.actions[0],expected)
                    attempts.append(frame)
        return attempts,predictor.call_count

    def test_positive_actions_bypass_exception(self):
        self.assertEqual(self.replay(1.,-1.,{}),([0],1))
        self.assertEqual(self.replay(-1.,1.,{}),([8],3))

    def test_exception_reopens_only_once(self):
        self.assertEqual(self.replay(-1.,0.,dict(coef=[0.],bias=1.)),([8],3))
        self.assertEqual(self.replay(-1.,-1.,dict(coef=[0.],bias=0.)),([],1))

    def test_veto_only_after_reopening_and_never_tries_again(self):
        calls = []
        def veto(env,a,b):
            calls.append((a['frame'],b['frame']))
            return True
        allow = dict(coef=[0.],bias=1.)
        self.assertEqual(self.replay(1.,-1.,allow,veto),([0],1))
        self.assertEqual(self.replay(-1.,1.,allow,veto),([8],3))
        self.assertEqual(self.replay(-1.,-1.,allow,veto),([],3))
        self.assertEqual(calls,[(0,8)])

    def test_accept_first_closes_retry(self):
        self.assertEqual(self.replay(1.,1.),([0],1))

    def test_rerank_once_and_only_on_exception(self):
        calls = []
        def rank(env,a,b):
            calls.append((a['frame'],b['frame']))
            return 7
        allow = dict(coef=[0.],bias=1.)
        self.assertEqual(self.replay(1.,-1.,allow,rerank=rank),([0],1))
        self.assertEqual(self.replay(-1.,1.,allow,rerank=rank),([8],3))
        self.assertEqual(self.replay(-1.,-1.,allow,rerank=rank,expected=7),([8],3))
        self.assertEqual(calls,[(0,8)])
        with self.assertRaises(ValueError):
            self.replay(-1.,-1.,allow,veto=rank,rerank=rank)

    def test_reject_then_stop(self):
        self.assertEqual(self.replay(-1.,0.),([],1))

    def test_reject_then_retry_once_at_next_alarm(self):
        self.assertEqual(self.replay(-1.,1.),([8],3))

    def test_terminal_attempt_has_no_executable_label(self):
        stop = dict(actions=[[12,3]],end=16,outcome='no_verified_route')
        result = compare(stop,stop,dict(frame=16),12)
        self.assertTrue(result['terminal'])
        self.assertIsNone(result['next'])
        self.assertEqual(result['gain'],0)
        with self.assertRaises(ValueError):
            compare(stop,stop,dict(frame=12),12)

    def test_recovered_and_unrelated_changes_are_separate(self):
        done = dict(end=40,frames=40,outcome='trace_end',decisions=10,edges=200,peak=20,margin_contact=None)
        fail = dict(done,end=36,frames=36,outcome='no_verified_route')
        rows = [dict(rejected=True,base=b,allow=a,stop=b,wait=w,changed=True,next=True)
                for b,a,w in [(done,fail,done),(fail,done,done),(fail,fail,done),(done,done,fail)]]
        result = metrics(rows,'wait')
        self.assertEqual((result['recovered'],result['protected']),(1,1))
        self.assertEqual((result['other_rescues'],result['other_losses']),(1,1))
        self.assertEqual((result['rescued'],result['lost']),(2,1))
