import unittest,torch
from training.direction_mass_loss import direction_mass_loss
class DirectionMassTests(unittest.TestCase):
 def test_matches_direct_probability_mass_and_reflection(self):
  torch.manual_seed(232);z=torch.randn(3,255,dtype=torch.float64);t=torch.tensor([124,127,134]);mask=torch.ones(3,dtype=torch.bool);p=z.softmax(-1);expected=-torch.stack((p[0,:127].sum(),p[1,127],p[2,128:].sum())).log().mean();torch.testing.assert_close(direction_mass_loss(z,t,mask),expected);torch.testing.assert_close(direction_mass_loss(z.flip(-1),254-t,mask),expected)
 def test_legitimate_repeat_target_and_unknown_mask(self):
  z=torch.randn(2,255,requires_grad=True);t=torch.tensor([127,999]);mask=torch.tensor([True,False]);loss=direction_mass_loss(z,t,mask);torch.testing.assert_close(loss,torch.nn.functional.cross_entropy(z[:1],t[:1]));loss.backward();self.assertEqual(float(z.grad[1].abs().sum()),0)
 def test_empty_mask_is_finite_zero_gradient(self):
  z=torch.randn(2,255,requires_grad=True);loss=direction_mass_loss(z,torch.tensor([999,999]),torch.zeros(2,dtype=torch.bool));self.assertEqual(float(loss.detach()),0);loss.backward();self.assertEqual(float(z.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
