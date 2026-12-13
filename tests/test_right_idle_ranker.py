import unittest

import torch

from agent.budget_ranker import DirectionRanker, RightIdleRanker


class RightIdleTests(unittest.TestCase):
    def test_single_and_batched_scores(self):
        base = DirectionRanker(5)
        model = RightIdleRanker(base)
        x = torch.randn(3, 9, 5)
        with torch.no_grad():
            for v in (x,x[0]):
                self.assertTrue(torch.equal(model(v),base(v)))
            model.adjust.bias.fill_(1.25)
            expected = base(x).clone()
            expected[:,0] -= 1.25
            expected[:,3] += 1.25
            self.assertTrue(torch.equal(model(x),expected))
        model(x).sum().backward()
        self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_preservation_swaps_only_strict_top_pair(self):
        model = RightIdleRanker(DirectionRanker(1), preserve_pair=True)
        model.base = torch.nn.Flatten(start_dim=-2)
        x = torch.tensor([[5,3,2,4,1,0,0,0,0], [5,4,2,4,1,0,0,0,0],
                          [3,6,5,2,1,0,0,0,0]],dtype=torch.float32).unsqueeze(-1)
        with torch.no_grad():
            model.adjust.bias.fill_(10.)
            actual = model(x)
        expected = x.squeeze(-1).clone()
        expected[0,0],expected[0,3] = 4.,5.
        self.assertTrue(torch.equal(actual,expected))
