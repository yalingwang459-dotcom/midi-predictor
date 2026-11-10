import unittest,torch
from torch.nn import functional as F
from training.terminal_prevalence_loss import terminal_loss
class PrevalenceTests(unittest.TestCase):
 def test_natural_stratification_matches_full_empirical_mean_and_gradient(self):
  a=torch.tensor([[1.,-1.],[0.,2.],[-1.,0.]],requires_grad=True);b=torch.tensor([[2.,3.]],requires_grad=True);weighted,_,_=terminal_loss(a,b,.25);pooled=F.cross_entropy(torch.cat([a,b]),torch.tensor([0,0,0,1]));torch.testing.assert_close(weighted,pooled);g=torch.autograd.grad(weighted,[a,b],retain_graph=True);h=torch.autograd.grad(pooled,[a,b]);self.assertTrue(all(torch.allclose(x,y) for x,y in zip(g,h)))
 def test_duplicate_positive_exposures_do_not_change_class_mass(self):
  a=torch.tensor([[2.,-2.]]);b=torch.tensor([[-1.,1.]]);x,_,_=terminal_loss(a,b,.002);y,_,_=terminal_loss(a,b.repeat(16,1),.002);torch.testing.assert_close(x,y)
 def test_invalid_masses_rejected(self):
  for mass in [0,1,-1]:
   with self.assertRaises(ValueError):terminal_loss(torch.zeros(2,2),torch.zeros(1,2),mass)
