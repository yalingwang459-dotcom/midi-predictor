import unittest
from training.contour_probability_audit import tail_direction,describe
class ContourAuditTest(unittest.TestCase):
 def test_strict_tail_breaks_on_repeat(self):
  self.assertEqual(tail_direction([60,62,64,65]),(1,3))
  self.assertEqual(tail_direction([60,62,62,61,59]),(-1,2))
  self.assertEqual(tail_direction([60,60]),(0,0))
 def test_note_mode_can_disagree_with_direction_mass(self):
  p=[0.]*255;p[128]=.4;p[125]=.3;p[126]=.3
  d=describe(p,[60,62,64]);self.assertTrue(d['continues_tail']);self.assertTrue(d['modal_note_disagrees_with_modal_sign']);self.assertEqual(d['modal_sign'],-1)
 def test_invalid_mass_is_reported_without_renormalization(self):
  p=[0.]*255;p[126]=.6;p[128]=.4
  self.assertAlmostEqual(describe(p,[0])['invalid_MIDI_mass'],.6)
 def test_bad_distribution_rejected(self):
  with self.assertRaises(ValueError):describe([0.]*255,[60])
