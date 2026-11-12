import unittest,torch
from training.context_failure_trace import describe_state,first_directional24
class TraceTests(unittest.TestCase):
 def sample(self):
  x=torch.zeros(1,3,9);x[0,:,1]=torch.tensor([0,2,0]);x[0,:,8]=torch.tensor([60/127,0,127/127]);heads=[torch.zeros(1,255),torch.zeros(1,2),torch.zeros(1,3),torch.zeros(1,3)];heads[0][0,128]=100;heads[0][0,126]=5;heads[2][0,1]=2;heads[3][0,2]=2;return x,torch.tensor([3]),heads
 def test_physical_mask_and_nonmutation(self):
  x,n,h=self.sample();before=x.clone();copies=[a.clone() for a in h];out=describe_state(x,n,h,['UNKNOWN','1/2','1'],['UNKNOWN','0','1/2']);self.assertEqual(out['mode_pitch'],126);self.assertTrue(torch.equal(before,x));self.assertTrue(all(torch.equal(a,b) for a,b in zip(h,copies)))
 def test_rest_register_does_not_become_a_low_pitch(self):
  x,n,h=self.sample();out=describe_state(x,n,h,['UNKNOWN','1/2','1'],['UNKNOWN','0','1/2']);self.assertEqual(out['context_pitch_min'],60);self.assertEqual(out['last8pitches'],[60,127]);self.assertTrue(out['pause_mode']);self.assertGreater(out['pause_mass'],.7)
 def test_onset_is_exact_and_does_not_forbid_short_legitimate_runs(self):
  self.assertIsNone(first_directional24([dict(pitch=i) for i in range(23)]));self.assertEqual(first_directional24([dict(pitch=i) for i in range(24)]),0);self.assertEqual(first_directional24([dict(pitch=i) for i in [50,50]+list(range(40,64))]),2)
 def test_same_pitch_and_large_leaps_are_not_stepwise_directional_run(self):
  self.assertIsNone(first_directional24([dict(pitch=60) for _ in range(96)]));self.assertIsNone(first_directional24([dict(pitch=3*i) for i in range(30)]))
 def test_batch_shape_rejected(self):
  x,n,h=self.sample()
  with self.assertRaises(ValueError):describe_state(x,torch.tensor([3,3]),h,['UNKNOWN','1/2','1'],['UNKNOWN','0','1/2'])
