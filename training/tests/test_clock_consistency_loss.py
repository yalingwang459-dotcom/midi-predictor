import unittest,torch
from training.clock_consistency_loss import clock_consistency_loss
class ClockLossTests(unittest.TestCase):
 def test_true_current_duration_not_next_note_duration(self):
  delta=torch.tensor([[.2,.8]],dtype=torch.float64).log();gap=torch.tensor([[.6,.4]],dtype=torch.float64).log();d=torch.tensor([.5],dtype=torch.float64);loss=clock_consistency_loss(delta,gap,d,[.5,1.],[0.,.5]);torch.testing.assert_close(loss,-torch.tensor(.2*.6+.8*.4,dtype=torch.float64).log())
 def test_impossible_short_onset_receives_gradient(self):
  z=torch.zeros(1,2,requires_grad=True);g=torch.zeros(1,1,requires_grad=True);loss=clock_consistency_loss(z,g,torch.tensor([.5]),[.25,.5],[0.]);loss.backward();self.assertGreater(float(z.grad[0,0]),0);self.assertLess(float(z.grad[0,1]),0)
 def test_no_compatible_pair_is_not_silently_fabricated(self):
  with self.assertRaises(ValueError):clock_consistency_loss(torch.zeros(1,1),torch.zeros(1,1),torch.tensor([.5]),[.25],[0.])
if __name__=='__main__':unittest.main()
