import copy,unittest
import torch
from training.visible_current_note import visible_history,visible_vector,VisibleCurrentModel
from training.persistent_attack_memory import completed_features
from training.tests.test_attack_timeline import clock
from training.tests.test_causal_tie_attacks import n,tie

class VisibleCurrentTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(17);self.model=VisibleCurrentModel(2,2,2,True)
  with torch.no_grad():self.model.rnn.weight_ih_l0[:,-2:].fill_(.1)
 def test_future_tied_total_not_visible_local_duration(self):
  a=visible_history(clock([n(0),tie(0)]));b=visible_history(clock([n(0),tie(0),n(1,d='3')]))
  self.assertEqual(visible_vector(a[0]),visible_vector(b[0]));self.assertTrue(a[0]['visible_outgoing_tie']);self.assertNotEqual(a[0]['known_duration_quarters'],b[0]['known_duration_quarters'])
 def test_current_total_future_metadata_gradient_zero(self):
  h=visible_history(clock([n(0),n(1,62),n(2,64)]));s=completed_features(h);s['timing'].requires_grad_();v=torch.tensor([visible_vector(e) for e in h],requires_grad=True);z=self.model.queries(s,[1],v);sum(a.sum() for a in z).backward()
  self.assertEqual(float(s['timing'].grad[1,-2:].abs().sum()),0);self.assertEqual(float(v.grad[[0,2]].abs().sum()),0);self.assertGreater(float(v.grad[1].abs().sum()),0)
 def test_visible_current_duration_can_affect_logits(self):
  h=visible_history(clock([n(0),n(1,62)]));s=completed_features(h);v=torch.tensor([visible_vector(e) for e in h]);changed=v.clone();changed[1,0]+=1
  self.assertTrue(any(not torch.equal(a,b) for a,b in zip(self.model.queries(s,[1],v),self.model.queries(s,[1],changed))))
 def test_cache_matches_source_queries(self):
  h=visible_history(clock([n(0),n(1,62),n(2,64)]));v=torch.tensor([visible_vector(e) for e in h]);cache,z=self.model.cache_init(h[:1])
  for i in range(3):
   for a,b in zip(z,self.model.queries(completed_features(h[:i+1]),[i],v[:i+1])):self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-6))
   if i<2:cache,z=self.model.cache_advance(cache,h[i+1])
 def test_legacy_window_forward_is_rejected(self):
  with self.assertRaises(ValueError):self.model({})
