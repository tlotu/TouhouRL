import unittest
from types import SimpleNamespace

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.replay_hrl import SCALE
from agent.short_planner import VECTORS
from scripts.live_budget_shadow import ShadowInputTracker


class ShadowInputTrackerTest(unittest.TestCase):
    def sample(self, tracker, start, action, previous, events):
        end = np.asarray(start) + 4 * VECTORS[action]
        scene = SimpleNamespace(player=start, bounds=(8., 376., 16., 432.), speed=2.)
        row = dict(action=action, next_observation=dict(player=end / SCALE - 1),
                   info=dict(delta_frames=2, timing=dict(previous_action=previous,
                             input_dispatch=dict(events=events))))
        return tracker.observe(scene, row), end

    def test_recovery_requires_three_consecutive_steady_samples(self):
        tracker = ShadowInputTracker()
        event, point = self.sample(tracker, [192., 384.], 4, 0, ['down', 'right'])
        self.assertEqual(event, 'lost')
        for events in ([], [], ['right'], [], []):
            event, point = self.sample(tracker, point, 4, 4, events)
            self.assertIsNone(event)
            self.assertFalse(tracker.belief)
        event, point = self.sample(tracker, point, 4, 4, [])
        self.assertEqual(event, 'reanchored')
        self.assertEqual(tracker.belief, {DirectionBuffer(4, 4)})
        self.assertEqual(tracker.source, 'steady_motion')
        event, _ = self.sample(tracker, point, 4, 4, [])
        self.assertIsNone(event)
        self.assertEqual(tracker.belief, {DirectionBuffer(4, 4)})

    def test_stationary_at_wall_cannot_anchor(self):
        tracker = ShadowInputTracker()
        tracker.belief = frozenset()
        for _ in range(5):
            event, _ = self.sample(tracker, [8., 200.], 0, 0, [])
            self.assertIsNone(event)
            self.assertFalse(tracker.belief)
