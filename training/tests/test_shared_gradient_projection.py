import unittest,torch
from training.shared_gradient_projection import project_pair
class ProjectionTests(unittest.TestCase):
 def test_aligned_and_zero_are_unchanged(self):
  for a,b in [(torch.tensor([1.,2.]),torch.tensor([2.,3.])),(torch.zeros(2),torch.ones(2))]:
   q,changed=project_pair(a,b);self.assertFalse(changed);torch.testing.assert_close(q,a+b)
 def test_conflicting_and_opposite_tasks(self):
  a=torch.tensor([1.,0.]);b=torch.tensor([-1.,1.]);q,c=project_pair(a,b);self.assertTrue(c);self.assertGreaterEqual(float(q@a),0);self.assertGreaterEqual(float(q@b),0);torch.testing.assert_close(q,torch.tensor([.5,1.5]))
  q,c=project_pair(a,-a);self.assertTrue(c);torch.testing.assert_close(q,torch.zeros(2))
