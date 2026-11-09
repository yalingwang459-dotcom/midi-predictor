import unittest,numpy as np
from training.interval_count_baseline import IntervalCounts,history

def t(p):return dict(role='note',pitch=p,written_duration_quarters='1')
class CountTests(unittest.TestCase):
 def test_interpolation_is_normalized_and_unseen_backs_off(self):
  rows=[dict(observed=[t(60),t(62)],target=t(64)),dict(observed=[t(60),t(62)],target=t(60))];m=IntervalCounts().fit(rows,[(0,1.),(1,1.)]);p=m.probabilities(rows[0]['observed']);self.assertAlmostEqual(p.sum(),1.);self.assertGreater(p[129],0);self.assertGreater(p[125],0)
  np.testing.assert_allclose(m.distribution((22,23,24,25),4),m.distribution((),0))
 def test_serialized_model_roundtrip(self):
  import json
  rows=[dict(observed=[t(60),t(62)],target=t(64)),dict(observed=[t(60),t(62)],target=t(60))];m=IntervalCounts().fit(rows,[(0,1.3),(1,.7)]);copy=IntervalCounts.from_payload(json.loads(json.dumps(m.payload())))
  np.testing.assert_allclose(m.probabilities(rows[0]['observed']),copy.probabilities(rows[0]['observed']),rtol=1e-12,atol=1e-12)
 def test_transposition_invariant_before_physical_mask(self):
  self.assertEqual(history([t(60),t(62),t(61)]),history([t(65),t(67),t(66)]));self.assertEqual(history([t(60),dict(role='rest',pitch=None,written_duration_quarters='1'),t(62)]),(2,))
 def test_repeats_allowed_and_only_physical_bounds_removed(self):
  m=IntervalCounts().fit([dict(observed=[t(60)],target=t(60))],[(0,1.)]);p=m.probabilities([t(0)]);self.assertEqual(p.argmax(),127);self.assertTrue((p[:127]==0).all());self.assertTrue((p[127:]>0).all())
 def test_returned_arrays_cannot_mutate_model_cache(self):
  prefix=[t(60),t(62)];m=IntervalCounts().fit([dict(observed=prefix,target=t(64))],[(0,1.)]);a=m.probabilities(prefix);a[:]=0;self.assertGreater(m.probabilities(prefix).sum(),0)
if __name__=='__main__':unittest.main()
