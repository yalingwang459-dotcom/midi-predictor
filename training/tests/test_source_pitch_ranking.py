import unittest
import torch
from training.source_pitch_ranking import source_pitch_rank_loss

class SourcePitchRankingTests(unittest.TestCase):
 def test_correct_class_is_excluded_from_competitors(self):
  z=torch.tensor([[5.,1.,0.]],requires_grad=True);value=source_pitch_rank_loss(z,torch.tensor([0]));self.assertAlmostEqual(float(value.detach()),float(torch.nn.functional.softplus(torch.tensor(-3.5))),places=6);value.backward();self.assertLess(float(z.grad[0,0]),0);self.assertGreater(float(z.grad[0,1]),0);self.assertEqual(float(z.grad[0,2]),0.)
 def test_true_repeat_and_true_exit_receive_symmetric_supervision(self):
  z=torch.zeros(2,255);z[0,127]=2;z[1,129]=2;z.requires_grad_();source_pitch_rank_loss(z,torch.tensor([128,127])).backward();self.assertLess(float(z.grad[0,128]),0);self.assertGreater(float(z.grad[0,127]),0);self.assertLess(float(z.grad[1,127]),0);self.assertGreater(float(z.grad[1,129]),0)
 def test_class_renaming_does_not_change_loss(self):
  z=torch.tensor([[.2,-.4,1.1],[.8,.3,-.2]]);y=torch.tensor([0,1]);permutation=torch.tensor([2,0,1]);renamed=torch.tensor([1,2]);self.assertTrue(torch.equal(source_pitch_rank_loss(z,y),source_pitch_rank_loss(z[:,permutation],renamed)))
 def test_rejects_malformed_training_targets(self):
  for logits,targets in [(torch.zeros(1,1),torch.tensor([0])),(torch.zeros(2,3),torch.tensor([0])),(torch.zeros(1,3),torch.tensor([3])),(torch.tensor([[float('nan'),0.]]),torch.tensor([0]))]:
   with self.assertRaises(ValueError):source_pitch_rank_loss(logits,targets)
