import unittest
from unittest.mock import patch

from scripts.evaluate_harmful_departures import HarmVeto, fit_veto, idle_target_and_cost, should_veto


class HarmVetoTest(unittest.TestCase):
    def test_targets_one_beneficial_delay_without_regression(self):
        for delta, expected in [((-10, 0), (True, 10)), ((-4, -10), (True, 10)),
                                ((0, 0), (False, 1)), ((-408, 324), (False, 324))]:
            self.assertEqual(idle_target_and_cost(delta), expected)

    def test_frame_cost_and_episode_weights(self):
        def row(group, delta):
            return dict(fingerprint=group, delta=delta, features=[1.])
        rows = [row('a', [-3, 0]), row('a', [0, 9]), row('b', [-1, 0])]
        model = fit_veto(rows, 'frame-cost')
        self.assertAlmostEqual(model['intercept'][0], (0.25 + 1.) / 2)
        self.assertTrue(should_veto(model, [1.]))
        self.assertFalse(should_veto(fit_veto(rows[:2], 'equal-cost'), [1.]))

    def test_requires_negative_predictions_for_both_delays(self):
        env = HarmVeto.__new__(HarmVeto)
        env.belief = ()
        geometry = {0: (2., 4.), 3: (2., 8.)}
        with patch('scripts.evaluate_harmful_departures.features', return_value=[1.]):
            for predictions, expected in [((-2., -1.), 0), ((-1., 0.), 3), ((1., -1.), 3)]:
                env.gate = dict(slopes=[[0., 0.]], intercept=predictions)
                self.assertEqual(env._select(geometry, {}), expected)

    def test_keeps_verified_movement_and_unfitted_geometry(self):
        env = HarmVeto.__new__(HarmVeto)
        env.gate = dict(slopes=[[0., 0.]], intercept=[-1., -1.])
        self.assertEqual(env._select({3: (1., 2.)}, {}), 3)
        self.assertEqual(env._select({0: (1., 2.), 3: (1., 1.)}, {}), 0)
