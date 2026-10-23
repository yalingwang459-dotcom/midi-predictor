import unittest
import torch
from training.melody_policy import validate_policy,adjustments,apply_policy,horizontal_stats
class MelodyPolicyTests(unittest.TestCase):
 def policy(self,**kw):return validate_policy(dict(enabled=True,low=48,high=84,tonic=None,horizontal=True,closing=False,**kw))
 def test_disabled_is_exact_model_score(self):
  score=torch.arange(128,dtype=torch.float32);out,_=apply_policy(score,[60,61,62],None)
  self.assertTrue(torch.equal(score,out))
 def test_register_is_hard_and_chromatic_scale_is_not_hard(self):
  p=validate_policy(dict(enabled=True,low=60,high=72,tonic=0))
  d,allowed,reasons=adjustments([60,64],p)
  self.assertFalse(allowed[59]);self.assertFalse(allowed[73]);self.assertTrue(allowed[66]);self.assertLess(d[66],d[65])
 def test_semitone_third_soft_penalty_not_first(self):
  d,a,r=adjustments([60,61,62],self.policy());self.assertLess(d[63],0);self.assertTrue(a[63])
  d,_,_=adjustments([60],self.policy());self.assertEqual(d[61],0)
 def test_leap_recovery_preference(self):
  d,_,_=adjustments([60,67],self.policy());self.assertGreater(d[65],d[72])
 def test_no_key_is_invented(self):
  d,_,_=adjustments([60],validate_policy(dict(enabled=True,horizontal=False)))
  self.assertEqual(d[61],d[62])
 def test_closing_requires_explicit_key(self):
  with self.assertRaises(ValueError):validate_policy(dict(enabled=True,closing=True))
  p=validate_policy(dict(enabled=True,tonic=0,closing=True,horizontal=False));d,_,_=adjustments([62],p)
  self.assertGreater(d[60],d[64])
 def test_stats_have_defined_denominator_and_empty_is_unknown(self):
  s=horizontal_stats([60,60,61,62]);self.assertEqual(s['transitions'],3);self.assertAlmostEqual(s['same_pitch_rate'],1/3);self.assertAlmostEqual(s['semitone_rate'],2/3);self.assertEqual(s['longest_same_pitch_run'],2)
  self.assertIsNone(horizontal_stats([60])['semitone_rate'])
 def test_repeated_interval_motif_detected(self):
  self.assertGreater(horizontal_stats([60,62,64,60,62,64,60,62,64])['repeated_three_interval_patterns'],0)
 def test_bad_config_rejected(self):
  for v in [dict(enabled=True,low=80,high=60),dict(enabled=True,tonic=True),dict(enabled=True,horizontal='yes')]:
   with self.assertRaises(ValueError):validate_policy(v)
 def test_single_pitch_range_selects_only_legal_pitch(self):
  score=torch.zeros(128);out,_=apply_policy(score,[60],validate_policy(dict(enabled=True,low=65,high=65)))
  self.assertEqual(out.argmax().item(),65);self.assertEqual(int(torch.isfinite(out).sum()),1)
