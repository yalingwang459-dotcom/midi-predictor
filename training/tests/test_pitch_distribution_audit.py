import unittest,torch,math
from training.pitch_distribution_audit import describe,js_divergence,aggregate,trajectory_onsets
class PitchDistribution(unittest.TestCase):
 def test_symmetric_distribution_can_have_negative_mode(self):
  x=torch.full((255,),-100.);x[125]=math.log(.4);x[128]=math.log(.2);x[129]=math.log(.3);x[133]=math.log(.1);r=describe(x)
  self.assertEqual(r['mode_interval'],-2);self.assertGreater(r['expected_interval'],0)
 def test_js_identity_symmetry(self):
  a=torch.arange(255).float()/10;b=-a;self.assertAlmostEqual(js_divergence(a,a),0);self.assertAlmostEqual(js_divergence(a,b),js_divergence(b,a));self.assertLessEqual(js_divergence(a,b),math.log(2)+1e-6)
 def test_zero_mass_and_aggregation(self):
  x=torch.full((255,),-1e9);x[127]=0;r=describe(x);self.assertEqual(r['mode_interval'],0);self.assertEqual(r['zero_mass'],1);self.assertEqual(aggregate([r,r])['mode_zero_fraction'],1)
 def test_raw_trajectory_onsets(self):
  events=[dict(pitch=p) for p in [70,68,60,62,60,62,60,62,0]];x=trajectory_onsets(events);self.assertEqual(x['first_pitch_cycle_three_repetitions'],dict(start=2,period=2));self.assertEqual(x['first_physical_midi_bound_attack'],8);self.assertIsNone(x['first_same24_window_start'])
if __name__=='__main__':unittest.main()
