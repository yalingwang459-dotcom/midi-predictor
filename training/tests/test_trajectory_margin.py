import unittest
import torch
from training.trajectory_margin import margin_loss

class MarginTests(unittest.TestCase):
 def test_absolute_margin_and_gradient(self):
  p=torch.tensor([-48.],requires_grad=True);n=torch.tensor([-24.],requires_grad=True)
  loss=margin_loss(p,n,24)
  self.assertAlmostEqual(float(loss.detach()),float(torch.nn.functional.softplus(torch.tensor(1.))),places=6)
  loss.backward();self.assertLess(float(p.grad),0);self.assertGreater(float(n.grad),0)
 def test_reference_improvement_is_not_absolute_preference(self):
  p=torch.tensor([-48.]);n=torch.tensor([-24.]);rp=torch.tensor([-72.]);rn=torch.tensor([-24.])
  self.assertLess(float(margin_loss(p,n,24,rp,rn)),float(margin_loss(p,n,24)))
 def test_invalid_shapes_and_reference(self):
  for args in ((torch.zeros(1),torch.zeros(2),24),(torch.zeros(1),torch.zeros(1),0),(torch.zeros(1),torch.zeros(1),24,torch.zeros(1),None)):
   with self.assertRaises(ValueError):margin_loss(*args)
