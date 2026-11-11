import unittest
import torch
from training.register_written_attack import RegisterWrittenModel
from training.residual_prefix_memory import ResidualPrefixModel,from_core
class ResidualPrefixMemoryTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(17);self.x=torch.zeros(2,6,9);self.x[:,:,0]=127;self.x[:,:,2]=.5;self.x[:,:,3:8]=torch.randn(2,6,5);self.x[:,:,8]=.5;self.n=torch.tensor([3,6]);self.base=RegisterWrittenModel(4,3)
 def test_initial_function_and_capacity_match_in_both_modes(self):
  left=from_core(self.base.state_dict(),4,3,'token',31);right=from_core(self.base.state_dict(),4,3,'history',31);self.assertEqual(sum(p.numel() for p in left.parameters()),sum(p.numel() for p in right.parameters()))
  for a,b in zip(left.state_dict().values(),right.state_dict().values()):self.assertTrue(torch.equal(a,b))
  for model in [left,right]:
   for mode in [True,False]:
    model.train(mode);self.base.train(mode)
    for a,b in zip(model(self.x,self.n),self.base(self.x,self.n)):self.assertTrue(torch.equal(a,b))
 def test_padding_cannot_influence_active_memory_even_after_heads_learn(self):
  for mode in ['token','history']:
   model=from_core(self.base.state_dict(),4,3,mode,31)
   for head in model.memory_heads:torch.nn.init.normal_(head.weight,std=.02)
   changed=self.x.clone();changed[0,3:,2:]=1000;changed[0,3:,0]=253;changed[0,3:,1]=1
   with torch.no_grad():
    for a,b in zip(model(changed,self.n),model(self.x,self.n)):self.assertTrue(torch.equal(a,b));self.assertTrue(torch.isfinite(a).all())
 def test_history_access_is_the_only_residual_connection_difference(self):
  token=from_core(self.base.state_dict(),4,3,'token',31)
  for head in token.memory_heads:torch.nn.init.normal_(head.weight,std=.02)
  history=ResidualPrefixModel(4,3,'history');history.load_state_dict(token.state_dict());changed=self.x.clone();changed[:,0,2]+=.8
  with torch.no_grad():
   self.assertTrue(torch.equal(token.memory_logits(changed,self.n)[0],token.memory_logits(self.x,self.n)[0]));self.assertFalse(torch.allclose(history.memory_logits(changed,self.n)[0],history.memory_logits(self.x,self.n)[0]))
 def test_zero_head_start_can_learn_upstream(self):
  model=from_core(self.base.state_dict(),4,3,'history',31);opt=torch.optim.AdamW(model.parameters(),lr=.001);loss=torch.nn.functional.cross_entropy(model(self.x,self.n)[0],torch.tensor([5,127]));loss.backward();self.assertEqual(float(model.memory_in.weight.grad.abs().sum()),0.);opt.step();opt.zero_grad();torch.nn.functional.cross_entropy(model(self.x,self.n)[0],torch.tensor([5,127])).backward();self.assertGreater(float(model.memory_in.weight.grad.abs().sum()),0.)
 def test_rejects_invalid_lengths_and_mode(self):
  with self.assertRaises(ValueError):ResidualPrefixModel(4,3,'future')
  model=from_core(self.base.state_dict(),4,3,'history',31)
  with self.assertRaises(ValueError):model(self.x,torch.tensor([0,6]))
