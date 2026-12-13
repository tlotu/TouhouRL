import unittest

from scripts.audit_leaf_pre_stop import handoff


class LeafHandoffTest(unittest.TestCase):
    def test_teacher_finishing_before_handoff_has_zero_student_frames(self):
        run = dict(start=100, teacher_end=102, reason='trace_end', baseline=dict(end=100, outcome='no_verified_route'),
                   steps=[dict(frame=100, after=102, action=3, ranking=[0, 1, 3], student=0)])
        result = handoff(run, 32)
        self.assertFalse(result['completed'])
        self.assertEqual((result['outcome'], result['student_frames']), ('trace_end', 0))
        self.assertEqual(result['counts'], {'outside_pair': 1})

    def test_fixed_handoff_uses_the_student_endpoint_at_that_boundary(self):
        run = dict(start=100, teacher_end=108, reason='control_limit', baseline=dict(end=104, outcome='no_verified_route'),
                   steps=[dict(frame=100, after=104, action=1, ranking=[0, 1], student=0,
                               handoff=dict(end=120, outcome='trace_end')),
                          dict(frame=104, after=108, action=0, ranking=[0, 2], student=0,
                               handoff=dict(end=112, outcome='no_verified_route'))])
        result = handoff(run, 4)
        self.assertTrue(result['handed_back'])
        self.assertEqual((result['end'], result['student_frames']), (120, 16))
        self.assertEqual(result['counts'], {'changed_selection': 1})
