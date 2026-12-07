"""Regression checks for robust, budget-limited replay search."""
import unittest
from dataclasses import replace

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Circle, Scene
from agent.replay_hrl import PADDING
from agent.swept_collision import SweptCollision
from scripts.evaluate_replay_budget import small_search
from scripts.compare_verified_order import MovementOrder, safer_choice


class BudgetSearchTests(unittest.TestCase):
    def test_only_pairs_of_verified_moves_can_be_reordered(self):
        env = MovementOrder.__new__(MovementOrder)
        for first, second, expected in [(0, 5, 0), (5, 0, 5), (5, 6, 6)]:
            details = {}
            self.assertEqual(env._select({first: (2., 2.), second: (3., 3.)}, details), expected)
            self.assertEqual(details['proposed'], expected)
        for valid in (0, 5):
            self.assertEqual(env._select({valid: (2., 2.)}, {}), valid)

    def test_geometry_requires_dominance_and_preserves_ties(self):
        first = (3., 12.)
        for second, expected in [((3., 12.), 5), ((4., 11.), 5), ((2., 20.), 5),
                                 ((3., 13.), 6), ((4., 12.), 6)]:
            self.assertEqual(safer_choice({5: first, 6: second}), expected)
        self.assertEqual(safer_choice({6: first}), 6)

    def test_selector_uses_existing_verified_paths_and_cost(self):
        scene = Scene((40., 40.), bounds=(0., 80., 0., 80.))
        belief = frozenset((DirectionBuffer(),))
        first, checked = small_search(scene, belief, [5, 6], 2)
        second, same = small_search(scene, belief, [5, 6], 2, select_verified=lambda g: next(reversed(g)))
        direct, _ = small_search(scene, belief, [6], 2)
        self.assertEqual((first[0].route.actions[0], second[0].route.actions[0]), (5, 6))
        self.assertEqual(second[0].route.actions, direct[0].route.actions)
        self.assertEqual((second[0].gap, second[0].ttc), (direct[0].gap, direct[0].ttc))
        np.testing.assert_array_equal(second[0].target, direct[0].target)
        self.assertEqual((checked, same), (20, 20))
        with self.assertRaises(ValueError):
            small_search(scene, belief, [5, 6], 2, select_verified=lambda g: 0)

    def test_second_proposal_survives_when_only_one_delay_hits_first(self):
        scene = Scene((20., 20.), circles=(Circle(29., 20., 0., 0., .1),),
                      bounds=(0., 80., 0., 80.), player_radius=.1)
        belief = frozenset((DirectionBuffer(),))
        model = SweptCollision(replace(scene, player_radius=scene.player_radius + PADDING))
        self.assertFalse(model.edges([(26., 20.)], [(28., 20.)], 3, 1)[0][0])
        for depth in (2, 3):
            only, checked = small_search(scene, belief, [3], depth)
            self.assertEqual((only, checked), ((), 1))
            choices, checked = small_search(scene, belief, [3, 0], depth)
            self.assertEqual(choices[0].route.actions[0], 0)
            self.assertEqual(len(choices[0].route.actions), depth)
            self.assertEqual(checked, 2 + 9 * (depth - 1))
