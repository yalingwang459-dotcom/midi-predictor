import unittest
from training.source_pattern_transitions import transition_kind,select_position
class TransitionReplayTest(unittest.TestCase):
 def test_both_sides_are_genuine_source_targets(self):
  self.assertEqual(transition_kind([60,62,64,65,67],3),'direction_continue')
  self.assertEqual(transition_kind([60,62,64,65,64],3),'direction_exit')
  self.assertEqual(transition_kind([60,60,60,60,60],3),'repeat_continue')
  self.assertEqual(transition_kind([60,60,60,60,62],3),'repeat_exit')
  self.assertIsNone(transition_kind([60,62,61,63,65],3))
 def test_short_context_cannot_claim_observed_pattern(self):
  self.assertEqual(select_position(2,2,{'direction_exit':[10]},0,0),(2,'short_context_kept'))
 def test_empty_pool_keeps_original_and_does_not_fake_label(self):
  self.assertEqual(select_position(2,4,{'direction_exit':[]},0,0),(2,'empty_pool_kept'))
 def test_each_stratum_selected(self):
  pools={k:[8] for k in ('direction_exit','direction_continue','repeat_exit','repeat_continue')}
  self.assertEqual([select_position(2,4,pools,j,99)[1] for j in range(4)],list(pools))
