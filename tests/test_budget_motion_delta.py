import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent.budget_ranker import DirectionRanker
from scripts.train_budget_motion_delta import COLUMNS, TemporalStudentEnv, augment_labels, widen
from scripts.train_budget_ranker import StudentEnv


class MotionDeltaTest(unittest.TestCase):
    def test_online_and_training_features_share_the_same_decision_history(self):
        inputs = [np.full((9, 28), i, np.float32) + np.arange(28, dtype=np.float32) * i
                  for i in (1, 3, 5, 7)]
        rows = [dict(source='train', episode=1, start=s, frame=f, features=x.tolist())
                for s, f, x in zip([0, 0, 340, 340], [0, 4, 340, 344], inputs)]
        augmented = augment_labels(rows)
        env = TemporalStudentEnv.__new__(TemporalStudentEnv)
        with patch.object(StudentEnv, '_rank_features', side_effect=inputs):
            for idx, row in enumerate(rows):
                env.start, env.frame = row['start'], row['frame']
                actual = env._rank_features(None, None)
                np.testing.assert_array_equal(actual, augmented[idx]['features'])
                expected = (np.zeros((9, 8)) if env.start == env.frame else
                            (inputs[idx] - inputs[idx - 1])[:, COLUMNS])
                np.testing.assert_array_equal(actual[:, 28:], expected)
        with self.assertRaises(ValueError):
            augment_labels([rows[0], dict(rows[1], frame=8)])

    def test_new_columns_do_not_change_initial_scores(self):
        base = DirectionRanker(28).eval()
        x = torch.randn(6, 9, 36)
        with torch.no_grad():
            torch.testing.assert_close(widen(base)(x), base(x[:, :, :28]))
