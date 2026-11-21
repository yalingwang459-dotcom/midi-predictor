import unittest,torch
from training.probability_note_selection import categorical,select_heads
class ProbabilityTests(unittest.TestCase):
 def test_inverse_cdf_uniform_grid_recovers_probability_mass(self):
  logits=torch.tensor([.1,.2,.7],dtype=torch.float64).log();draws=[(i+.5)/100 for i in range(100)];counts=[sum(categorical(logits,u)==k for u in draws) for k in range(3)];self.assertEqual(counts,[10,20,70])
 def test_zero_mass_is_skipped_and_no_content_based_reroll(self):
  self.assertEqual(categorical(torch.tensor([-float('inf'),0.]),0.),1)
  for u in [0.,.1,.9,.999]:self.assertEqual(categorical(torch.tensor([-1000.,0.,-1000.]),u),1)
 def test_pitch_only_leaves_other_heads_greedy(self):
  z=[torch.tensor([[0.,1.,2.]]) for _ in range(5)];chosen,_=select_heads(z,'pitch_sample',[.01]*5);self.assertEqual(chosen,[0,2,2,2,2]);greedy,_=select_heads(z,'greedy');self.assertEqual(greedy,[2]*5)
if __name__=='__main__':unittest.main()
