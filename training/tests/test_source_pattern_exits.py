import unittest
from training.source_pattern_exits import exit_kind
class SourceExitTests(unittest.TestCase):
 def test_only_actual_exit_target_is_replayed(self):
  for p,expected in [([60]*4+[62],'repeat_exit'),([60,62,60,62,64],'alternation_exit'),([60,62,64,65,64],'ascending_exit'),([65,64,62,60,60],'descending_exit'),([60,62,64,65,67],None),([60]*5,None),([60,62,60,62,60],None)]:self.assertEqual(exit_kind(p,3),expected)
 def test_no_missing_future_or_short_context(self):
  self.assertIsNone(exit_kind([60,62,64,65],3));self.assertIsNone(exit_kind([60,62,60,64],2))
