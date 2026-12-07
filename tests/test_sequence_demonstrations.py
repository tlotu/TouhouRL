import unittest

from scripts.distill_cross_episode_teacher import demonstrations


class SequenceDemonstrationTests(unittest.TestCase):
    def test_requires_two_failed_controls_and_two_complete_student_handoffs(self):
        steps = [dict(after=i*4, action=2, ranking=[2, 0], features=[[0.0]],
                      handoff=dict(outcome='trace_end')) for i in range(1, 17)]
        valid = dict(start=0, baseline=dict(outcome='no_verified_route'), steps=steps)
        ended_by_teacher = dict(valid, steps=[*steps[:-1], dict(after=64, action=2)])
        for other, count in [(valid, 32), (dict(valid, steps=steps[:-1]), 0),
                             (dict(valid, baseline=dict(outcome='trace_end')), 0), (ended_by_teacher, 0)]:
            root = dict(state=dict(fingerprint='ep'), runs=[valid, other])
            self.assertEqual(len(demonstrations(dict(roots=[root]))), count)
