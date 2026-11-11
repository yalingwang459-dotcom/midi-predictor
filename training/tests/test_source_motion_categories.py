import unittest
from training.source_motion_categories import observed_motion,motion_category

class SourceMotionCategoriesTests(unittest.TestCase):
 def tokens(self,pitches):return [dict(pitch=p) for p in pitches]
 def test_same_and_direction_are_distinct_and_silence_preserves_attack_history(self):
  self.assertEqual(observed_motion(self.tokens([60,None,62,63,65]))['step_intervals'],3)
  state=observed_motion(self.tokens([60,62,None,62,62]));self.assertEqual(state['equal_attacks'],3);self.assertEqual(state['step_intervals'],0)
 def test_turn_and_leap_break_step_tail(self):
  self.assertEqual(observed_motion(self.tokens([60,62,64,63]))['step_intervals'],1)
  self.assertEqual(observed_motion(self.tokens([60,62,67]))['step_intervals'],0)
  self.assertEqual(observed_motion(self.tokens([60,58,57]))['direction'],-1)
 def test_all_midi_deltas_have_one_category(self):
  for direction in [-1,1]:
   for delta in range(-127,128):
    label=motion_category(delta,direction)
    self.assertEqual(label=='opposite_direction',delta*direction<0)
    self.assertEqual(label=='same_pitch',delta==0)
    self.assertEqual(label=='same_direction_step',delta*direction in (1,2))
  with self.assertRaises(ValueError):motion_category(1,0)
