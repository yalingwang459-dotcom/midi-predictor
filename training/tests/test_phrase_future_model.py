import unittest
import torch
from training.phrase_future_model import PhraseFutureModel
from training.temporal_note_model import features
class PhraseFutureTest(unittest.TestCase):
 def test_single_note_matches_first_future_and_horizon_is_used(self):
  torch.set_num_threads(1);torch.manual_seed(60);m=PhraseFutureModel().eval();x=torch.tensor([features([(0,0,60,24,80)],[[14,0]],64)])
  with torch.no_grad():
   all_z=m(x,True);one=m(x)
   for a,b in zip(all_z,one):self.assertTrue(torch.equal(a[:,0],b))
   m.horizon.weight[0].fill_(.5);changed=m(x)
  self.assertFalse(torch.equal(one[2],changed[2]));self.assertEqual(len(m.norm._forward_hooks),0)
 def test_all_future_positions_receive_gradient(self):
  torch.set_num_threads(1);m=PhraseFutureModel();x=torch.tensor([features([(0,0,60,24,80)],[[14,0]],64)]);z=m(x,True);loss=sum(v.square().mean() for v in z[1:]);loss.backward();self.assertTrue((m.horizon.weight.grad.abs().sum(-1)>0).all())
if __name__=='__main__':unittest.main()
