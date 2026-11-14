import copy,unittest
import torch
from training.persistent_attack_memory import completed_features,PersistentAttackModel
from training.tests.test_long_attack_window import history

class PersistentMemoryTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(17);self.model=PersistentAttackModel(2,2,2)
 def test_cache_equals_full_prefix_queries(self):
  h=history(20);cache,z=self.model.cache_init(h[:1])
  for i in range(20):
   expected=self.model.queries(completed_features(h[:i+1]),[i])
   for a,b in zip(z,expected):self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-6))
   if i<19:cache,z=self.model.cache_advance(cache,h[i+1])
 def test_future_and_current_duration_mutation_do_not_change_query(self):
  a=completed_features(history(8));b=copy.deepcopy(a);b['pitch'][4:]=90;b['timing'][3:,-2:]=9
  for x,y in zip(self.model.queries(a,[3]),self.model.queries(b,[3])):self.assertTrue(torch.equal(x,y))
 def test_future_and_current_duration_gradients_zero(self):
  b=completed_features(history(8));b['timing'].requires_grad_();z=self.model.queries(b,[3]);sum(h.sum() for h in z).backward()
  self.assertEqual(float(b['timing'].grad[4:].abs().sum()),0);self.assertEqual(float(b['timing'].grad[3,-2:].abs().sum()),0);self.assertGreater(float(b['timing'].grad[:3].abs().sum()),0)
 def test_observed_duration_update_without_source_lookahead(self):
  h=history(3);h[0]['known_duration_quarters']=None;cache,_=self.model.cache_init(h[:1]);cache,z=self.model.cache_advance(cache,h[1],observed_previous_duration='2');h[0]['known_duration_quarters']='2'
  for x,y in zip(z,self.model.queries(completed_features(h[:2]),[1])):self.assertTrue(torch.allclose(x,y,atol=1e-6,rtol=1e-6))
