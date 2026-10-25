import copy,unittest
import torch
from training.stable_note_sampling import sample_pitch

class SamplingTests(unittest.TestCase):
 def context(self):return [(0,0,77,12,80),(12,0,77,12,80)],[[14,0],[14,12]]
 def test_stable_identical_context_no_global_rng_or_input_change(self):
  n,t=self.context();z=torch.arange(128).float()/20;before=z.clone();rng=torch.random.get_rng_state();first=sample_pitch(z,n,t);self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));torch.rand(20);self.assertEqual(first,sample_pitch(z,n,t));torch.testing.assert_close(z,before);self.assertEqual(n,self.context()[0])
 def test_cursor_in_key_changes_even_if_model_features_repeat(self):
  n,t=self.context();a=sample_pitch(torch.zeros(128),n,t)[1];shift=[(p+96,*rest) for p,*rest in n];b=sample_pitch(torch.zeros(128),shift,t)[1];self.assertNotEqual(a['context_fingerprint'],b['context_fingerprint'])
 def test_repeated_pitch_is_not_banned_or_capped(self):
  n,t=self.context();z=torch.full((128,),float('-inf'));z[77]=100
  for _ in range(24):
   p,proof=sample_pitch(z,n,t);self.assertEqual(p,77);self.assertEqual(proof['candidate_count'],1);n.append((n[-1][0]+12,0,p,12,80));t.append([14,n[-1][0]%96])
 def test_only_probability_supported_candidates_and_midi_bounds(self):
  n,t=self.context();z=torch.full((128,),float('-inf'));z[0]=0;z[127]=0
  for seed in range(32):self.assertIn(sample_pitch(z,n,t,seed=seed)[0],(0,127))
 def test_invalid_nonfinite_parameters_rejected(self):
  n,t=self.context()
  for cfg in ({'temperature':0},{'temperature':float('nan')},{'top_p':0},{'seed':True}):
   with self.assertRaises(ValueError):sample_pitch(torch.zeros(128),n,t,**cfg)
  for bad in (float('nan'),float('inf')):
   z=torch.zeros(128);z[0]=bad
   with self.assertRaises(ValueError):sample_pitch(z,n,t)

class RecoveryTests(unittest.TestCase):
 def test_short_repetition_keeps_greedy(self):
  from training.stable_note_sampling import recover_pitch
  z=torch.zeros(128);z[77]=2;n=[(0,0,77,12,80),(12,0,77,12,80)];t=[[14,0],[14,12]]
  p,r=recover_pitch(z,n,t);self.assertEqual(p,77);self.assertFalse(r['recovery_triggered'])
 def test_recovery_still_allows_arbitrarily_long_same_pitch(self):
  from training.stable_note_sampling import recover_pitch
  z=torch.full((128,),float('-inf'));z[77]=2;n=[(i*12,0,77,12,80) for i in range(24)];t=[[14,i*12%96] for i in range(24)]
  p,r=recover_pitch(z,n,t);self.assertEqual(p,77);self.assertTrue(r['recovery_triggered']);self.assertEqual(r['observed_run_length'],24)
