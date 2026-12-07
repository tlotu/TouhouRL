import unittest

import numpy as np
from scripts.train_grouped_departures import endpoint_groups

from agent.direction_buffer import DirectionBuffer
from scripts.collect_idle_departures import FIELDS
from scripts.evaluate_idle_departure_gate import ContextOrder, DepartureOrder
from scripts.train_budget_motion_delta import augment
from scripts.train_idle_departure_gate import fit, predict


class DepartureGateTests(unittest.TestCase):
    def test_endpoint_groups_require_same_episode_move_and_four_absolute_outcomes(self):
        def row(frame, ep='a', move=5, end=200, outcome='trace_end'):
            trials = [[dict(frames=180-frame, outcome='stop') for _ in range(2)],
                      [dict(frames=190-frame, outcome='stop'), dict(frames=end-frame, outcome=outcome)]]
            return dict(fingerprint=ep, move=move, frame=frame, trials=trials, origins=[[0, 0]], features=[0])

        rows = [row(80), row(60), row(80, ep='b'), row(80, move=6), row(80, end=201), row(80, outcome='stop')]
        groups = endpoint_groups(rows)
        self.assertEqual(len(groups), 5)
        self.assertEqual([r['frame'] for r in next(iter(groups.values()))], [60, 80])

    def test_context_uses_scored_actions_and_causal_eight_frame_changes(self):
        env = ContextOrder.__new__(ContextOrder)
        env.belief = frozenset([DirectionBuffer()])
        previous = np.ones((9, 28), dtype=np.float32)
        current = previous.copy()
        current[0, [13, 15]] += [2, -1]
        current[5, [13, 15]] += [-1, 3]
        scores = np.array([6, 0, 0, 0, 0, 4, 0, 0, 0])
        geometry = {0: (2., 2.), 5: (3., 2.)}
        for prior, expected in [(None, [2, 0, 0, 0, 0]), (previous, [2, 2, -1, -3, 4])]:
            top, _ = env._rank_scored(scores, augment(current, prior), [5, 0, 1])
            self.assertEqual(top, [0, 5])
            self.assertEqual(env._gate_features(geometry, 5, {})[len(FIELDS):], expected)

    def test_gate_applies_only_to_geometry_supported_departures(self):
        env = DepartureOrder.__new__(DepartureOrder)
        env.belief = frozenset([DirectionBuffer()])
        positive = dict(slopes=np.zeros((len(FIELDS), 2)), intercept=[1., 2.])
        env.gate = positive
        self.assertEqual(env._select({0: (2., 2.), 5: (3., 2.)}, {}), 5)
        self.assertEqual(env._select({0: (2., 2.), 5: (3., 1.)}, {}), 0)
        env.gate = dict(positive, intercept=[1., 0.])
        for eligible in ({0: (2., 2.), 5: (3., 2.)}, {0: (2., 2.)}):
            self.assertEqual(env._select(eligible, {}), 0)
        self.assertEqual(env._select({5: (2., 2.), 0: (3., 2.)}, {}), 0)
        self.assertEqual(env._select({5: (2., 2.), 6: (3., 2.)}, {}), 6)

    def test_fit_weights_episodes_equally_and_handles_constant_features(self):
        one = dict(fingerprint='a', features=[0., 1.], delta=[600, 32])
        two = dict(fingerprint='b', features=[0., 1.], delta=[0, -16])
        np.testing.assert_allclose(predict(fit([one, one, two]), [0., 1.]), [64., 8.])
