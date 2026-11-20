import unittest,torch
from training.direction_ranking_loss import direction_margin_loss
class DirectionRankingTests(unittest.TestCase):
 def test_all_three_true_directions_receive_symmetric_gradients(self):
  for truth,wrong in ((129,125),(125,129),(127,129)):
   z=torch.zeros(1,255);z[0,wrong]=2;z.requires_grad_();before=z.detach().clone();loss=direction_margin_loss(z,torch.tensor([truth]),torch.tensor([True]));self.assertGreater(float(loss.detach()),0);loss.backward();self.assertLess(float(z.grad[0,truth]),0);self.assertGreater(float(z.grad[0,wrong]),0);self.assertTrue(torch.equal(z.detach(),before))
 def test_correct_margin_and_excluded_labels(self):
  z=torch.zeros(2,255);z[0,129]=3;z[1,127]=3;z.requires_grad_();self.assertEqual(float(direction_margin_loss(z,torch.tensor([129,127]),torch.tensor([True,True])).detach()),0);loss=direction_margin_loss(z,torch.tensor([-100,-100]),torch.tensor([False,False]));loss.backward();self.assertTrue(torch.equal(z.grad,torch.zeros_like(z)))
 def test_invalid_classes_rejected(self):
  with self.assertRaises(ValueError):direction_margin_loss(torch.zeros(1,255),torch.tensor([255]),torch.tensor([True]))
if __name__=='__main__':unittest.main()
