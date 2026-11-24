import math,unittest,torch
from training.source_prefix_contrast import source_prefix_contrast
class PrefixContrastTest(unittest.TestCase):
 def test_equal_context_predictions_have_log2loss(self):
  z=torch.zeros(4,255);self.assertAlmostEqual(float(source_prefix_contrast(z)),math.log(2),places=6)
 def test_genuine_source_order_gets_lower_loss(self):
  z=torch.zeros(2,255);z[1,127]=2.;a=source_prefix_contrast(z);b=source_prefix_contrast(z.flip(0));self.assertLess(float(a),float(b))
 def test_gradient_differentiates_contexts_without_selecting_changed_pitch(self):
  z=torch.zeros(2,255,requires_grad=True);source_prefix_contrast(z).backward();self.assertGreater(float(z.grad[0,127]),0.);self.assertLess(float(z.grad[1,127]),0.);self.assertEqual(len(torch.unique(z.grad[0,:127])),1)
 def test_additive_logit_offsets_do_not_change_source_comparison(self):
  torch.manual_seed(3);z=torch.randn(4,255);shift=torch.tensor([4.,-3.,10.,2.])[:,None];torch.testing.assert_close(source_prefix_contrast(z),source_prefix_contrast(z+shift))
 def test_extreme_repeat_odds_remain_finite(self):
  z=torch.zeros(2,255,requires_grad=True)
  with torch.no_grad():z[0,127]=1000.;z[1,127]=-1000.
  loss=source_prefix_contrast(z);self.assertTrue(torch.isfinite(loss));loss.backward();self.assertTrue(torch.isfinite(z.grad).all())
 def test_invalid_pair_shapes_rejected(self):
  for z in (torch.zeros(3,255),torch.zeros(0,255),torch.zeros(2,128)):
   with self.assertRaises(ValueError):source_prefix_contrast(z)
