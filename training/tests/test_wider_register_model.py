import unittest,torch
from training.register_written_attack import RegisterWrittenModel
from training.wider_register_model import warm
class WiderTests(unittest.TestCase):
 def test_widening_preserves_initial_function_and_old_parameters(self):
  torch.manual_seed(17);parent=RegisterWrittenModel(12,14);state={k:v.clone() for k,v in parent.state_dict().items()};x=torch.zeros(3,9,9);x[:,:,0]=127;x[:,:,2:]=torch.randn(3,9,7);n=torch.tensor([9,5,1]);wide=warm(state,12,14,128,17)
  self.assertEqual(sum(p.numel() for p in wide.parameters()),102475)
  self.assertTrue(all(torch.allclose(a,b,atol=2e-6,rtol=1e-6) for a,b in zip(parent(x,n),wide(x,n))))
  self.assertTrue(all(torch.equal(v,state[k]) for k,v in parent.state_dict().items()))
  for head in wide.heads:self.assertEqual(int(torch.count_nonzero(head.weight[:,48:])),0)
 def test_small_control_is_exact_and_copies_are_independent(self):
  old=RegisterWrittenModel(12,14);a=warm(old.state_dict(),12,14,48,17);b=warm(old.state_dict(),12,14,48,17)
  self.assertTrue(all(torch.equal(v,a.state_dict()[k]) for k,v in old.state_dict().items()))
  with torch.no_grad():a.pitch.weight.zero_()
  self.assertTrue(torch.equal(old.pitch.weight,b.pitch.weight))
if __name__=='__main__':unittest.main()
