import unittest
from training.observed_input_aliases import alias_summary,input_bytes
class AliasTests(unittest.TestCase):
 def row(self,target):return dict(canonical_work='w',source_line='l',observed=[dict(pitch=60)],target=dict(pitch=target))
 def test_identical_observed_inputs_can_have_multiple_legitimate_targets(self):
  r=alias_summary([self.row(62),self.row(64)],[[[0.]*9],[[0.]*9]]);self.assertEqual(r['conflicting_pitch_input_groups'],1);self.assertEqual(r['maximum_source_pitch_agreement_fraction'],.5)
 def test_register_or_length_changes_are_not_same_input(self):
  a=[[0.]*9];b=[[0.]*8+[.5]];self.assertNotEqual(input_bytes(a),input_bytes(b));self.assertNotEqual(input_bytes(a),input_bytes(a+a))
