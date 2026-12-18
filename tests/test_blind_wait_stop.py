"""Test matched branches and distinguish trace completion from progress."""
import unittest
from copy import deepcopy

from scripts.blind_wait_stop import totals, validate


class BlindWaitTests(unittest.TestCase):
    def pair(self):
        parent = dict(end=40,frames=40,outcome='trace_end',actions=[[0,0],[4,0]],
                      decisions=10,events=[],changes=[])
        wait = dict(parent,end=24,frames=24,outcome='no_verified_route',actions=[[0,0],[4,3]],
                    decisions=6,events=[dict(event=dict(frame=4),choice='wait')],changes=[dict(frame=4)])
        safe = dict(parent,events=[dict(event=dict(frame=4),choice='stop')])
        return dict(parent=parent,wait=wait,next_safe=safe)

    def test_stop_requires_parent_actions(self):
        row = self.pair()
        validate(row)
        row['next_safe']['actions'] = row['wait']['actions']
        with self.assertRaises(ValueError):
            validate(row)

    def test_accept_requires_matched_prefix(self):
        row = self.pair()
        row['next_safe'] = deepcopy(row['wait'])
        validate(row)
        row['wait']['actions'][0][1] = 3
        with self.assertRaises(ValueError):
            validate(row)

    def test_shorter_does_not_imply_lost_completion(self):
        row = self.pair()
        row['parent']['outcome'] = 'no_verified_route'
        result = totals([row])['wait']
        self.assertEqual((result['shorter'],result['lost'],result['gain']),(1,0,-16))
