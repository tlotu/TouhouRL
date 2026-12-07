import unittest

import torch

from scripts.distill_protected_sequence import protection
from scripts.train_budget_first_miss import top_two_penalty


class ProtectedSequenceTest(unittest.TestCase):
    def test_penalty_targets_second_legal_competitor_and_allows_one_above(self):
        scores = torch.tensor([[1., 4., 2., 9.], [2., 4., 1., 9.], [0., 5., 6., 9.]], requires_grad=True)
        legal = torch.tensor([[True, True, True, False], [True, True, True, False], [True, True, False, False]])
        value = top_two_penalty(scores, legal, torch.zeros(3, dtype=torch.long), torch.ones(3), 0.25)
        self.assertAlmostEqual(value.item(), 1.25 / 3)
        value.backward()
        expected = torch.tensor([[-1., 0., 1., 0.], [0.] * 4, [0.] * 4]) / 3
        torch.testing.assert_close(scores.grad, expected)

    def test_duplicate_holds_do_not_outweigh_other_episodes(self):
        first = dict(features=[[0.]] * 9, legal=[True] * 9, teacher=2, group='first')
        batch, counts = protection([first, first, dict(first, teacher=1), dict(first, group='other')])
        self.assertEqual(counts, {'first': 2, 'other': 1})
        torch.testing.assert_close(batch[3], torch.tensor([0.5, 0.5, 1.]))
