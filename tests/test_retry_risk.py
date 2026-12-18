"""Test causal observation, dual-delay labels and within-episode deduplication."""
import unittest
from types import SimpleNamespace

import numpy as np

from agent.direction_buffer import DirectionBuffer
from scripts.distill_retry_risk import examples, features, target
from scripts.label_retry_risk import observe


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(frame=4,action=0,inputs=[.5]*12)
        self.b = dict(frame=8,action=3,inputs=[.6]*12)
        self.env = SimpleNamespace(frame=8,scene=SimpleNamespace(speed=2),
            history=[dict(frame=4,start=[0,0],end=[6,0])],full_ranking=[0,3],
            belief={DirectionBuffer(requested=3,applied=0,pending=(3,))},
            student_input=np.zeros((9,36)))

    def test_observation_has_no_hidden_delay_dependency(self):
        obs = observe(self.env,self.a,self.b)
        self.assertEqual(obs['motion'],[.75,0])
        self.assertEqual(obs['queue'],[0,0,1,0,1,0,1,1])
        self.env.fixed_delay,self.env.buffer = 1,DirectionBuffer()
        self.assertEqual(obs,observe(self.env,self.a,self.b))
        self.assertEqual(features(self.a,self.b,obs).shape,(67,))
        self.assertEqual(features(self.a,self.b,obs,'joint').shape,(41,))

    def test_any_loss_overrides_rescue(self):
        row = dict(lag=0,trials=[dict(delta=1),dict(delta=-1)])
        self.assertEqual(target(row),1)
        self.assertEqual(target(row,'matched'),-1)
        row['trials'] = [dict(delta=0)]*2
        self.assertEqual(target(row),0)
        self.assertEqual(target(row,'all_safe'),-1)

    def test_duplicate_inputs_keep_loss_and_preserve_episode_split(self):
        r = dict(group='a',first=self.a,retry=self.b,obs=observe(self.env,self.a,self.b),
                 value=-1,lag=0,trials=[dict(delta=1)]*2)
        loss = dict(r,trials=[dict(delta=-1)]*2)
        rows = [r,loss,r,dict(r,group='b')]
        self.assertEqual([y for g,x,y in examples(rows,'risk')],[1,-1])
        self.assertEqual(examples(rows,'active'),[])
