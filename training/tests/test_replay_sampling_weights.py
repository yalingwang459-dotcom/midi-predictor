import unittest
from fractions import Fraction
from training.replay_sampling_weights import source_measures,importance_by_source
class ReplaySamplingWeightTests(unittest.TestCase):
 def setUp(self):self.cohorts=[[0,1,2],[3,4],[5,6,7],[0],[8,9]];self.waits=[1,3,8];self.duration=[2,3,5]
 def test_measures_normalize_and_overlapping_background_membership_adds(self):
  p,q=source_measures(self.cohorts,self.waits,self.duration);self.assertEqual(sum(p.values()),1);self.assertEqual(sum(q.values()),1);self.assertEqual(p[0],Fraction(32,128*3)+Fraction(16,128))
 def test_exact_expected_weighted_loss_restores_original_mixture(self):
  p,q=source_measures(self.cohorts,self.waits,self.duration)
  for f in [lambda i:1,lambda i:i*i,lambda i:i in self.waits,lambda i:i==3]:self.assertEqual(sum(q[i]*(p[i]/q[i])*f(i) for i in p),sum(p[i]*f(i) for i in p))
 def test_weights_positive_and_retained_background_not_dropped(self):
  weights=importance_by_source(self.cohorts,self.waits,self.duration);self.assertEqual(set(weights),set(range(10)));self.assertTrue(all(0<w<=1.6 for w in weights.values()))
 def test_nonreplayed_source_in_underrepresented_cohort_gets_upweight(self):
  weights=importance_by_source(self.cohorts,self.waits,self.duration);self.assertEqual(weights[4],1.6);self.assertEqual(weights[6],4/3)
 def test_unadmitted_or_duplicate_rows_rejected(self):
  for waits in [[99],[1,1],[]]:
   with self.assertRaises(ValueError):source_measures(self.cohorts,waits,self.duration)
 def test_does_not_mutate_cohort_membership(self):
  original=repr((self.cohorts,self.waits,self.duration));importance_by_source(self.cohorts,self.waits,self.duration);self.assertEqual(original,repr((self.cohorts,self.waits,self.duration)))
