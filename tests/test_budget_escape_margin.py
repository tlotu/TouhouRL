"""Checks for the buffered laser clearance deadline feature."""
import unittest

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import Scene, TimedLaser
from scripts.audit_budget_escape_margin import margins, warning


class EscapeMarginTests(unittest.TestCase):
    def test_one_frame_input_delay_can_consume_last_escape_frame(self):
        beam = TimedLaser(100., 20., 100., 200., 0., 2., 60.)
        scene = Scene((100., 100.), lasers=(beam,))
        on, wave = warning(scene)
        self.assertEqual(margins(scene, DirectionBuffer(), on, wave, False, [7]), [0])
        self.assertEqual(margins(scene, DirectionBuffer(), on, wave, True, [7]), [-1])

    def test_stationary_player_already_clear_keeps_full_margin(self):
        beam = TimedLaser(120., 20., 120., 200., 0., 6., 60.)
        scene = Scene((100., 100.), lasers=(beam,))
        on, wave = warning(scene)
        self.assertEqual(margins(scene, DirectionBuffer(), on, wave, True, [0]), [6])
