import copy,unittest
import torch
from training.observed_attack_progress import ObservedProgressModel
from training.visible_current_note import visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.tests.test_attack_timeline import clock
from training.tests.test_causal_tie_attacks import n,tie

class ProgressTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(17);self.history=visible_history(clock([n(0),n(1,62),n(2,64),n(3,65)]));self.seq=completed_features(self.history);self.meta=torch.tensor([visible_vector(e) for e in self.history])
 def test_cache_count_and_native_queries_agree(self):
  model=ObservedProgressModel(2,2,2,True);cache,z=model.cache_init(self.history[:1])
  for i in range(4):
   self.assertEqual(cache['count'],i+1);self.assertEqual(float(cache['current'][35].detach()),0.)
   for a,b in zip(z,model.queries(completed_features(self.history[:i+1]),[i],self.meta[:i+1])):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
   if i<3:cache,z=model.cache_advance(cache,self.history[i+1])
 def test_future_rows_and_current_total_hidden(self):
  model=ObservedProgressModel(2,2,2,True);s=copy.deepcopy(self.seq);s['timing'].requires_grad_();meta=self.meta.clone().requires_grad_();sum(x.sum() for x in model.queries(s,[1],meta)).backward()
  self.assertEqual(float(s['timing'].grad[1,-2:].abs().sum()),0.);self.assertEqual(float(s['timing'].grad[2:].abs().sum()),0.);self.assertEqual(float(meta.grad[[0,2,3]].abs().sum()),0.)
 def test_control_progress_column_has_zero_gradient(self):
  model=ObservedProgressModel(2,2,2,False);sum(x.sum() for x in model.queries(self.seq,[2],self.meta)).backward();self.assertEqual(float(model.rnn.weight_ih_l0.grad[:,35].abs().sum()),0.)
 def test_enabled_progress_column_can_learn_from_zero(self):
  model=ObservedProgressModel(2,2,2,True)
  with torch.no_grad():model.rnn.weight_ih_l0[:,35]=0
  sum(x.sum() for x in model.queries(self.seq,[2],self.meta)).backward();self.assertGreater(float(model.rnn.weight_ih_l0.grad[:,35].abs().sum()),0.)
 def test_tie_continuation_not_counted_as_new_attack(self):
  history=visible_history(clock([n(0),tie(0),n(1),n(2,64)]));self.assertEqual(len(history),2);model=ObservedProgressModel(2,2,2,True);cache,_=model.cache_init(history);self.assertEqual(cache['count'],2)
 def test_invalid_cache_count_rejected(self):
  model=ObservedProgressModel(2,2,2,True);cache,_=model.cache_init(self.history)
  for invalid in (0,-1,True,1.5):
   changed=dict(cache,count=invalid)
   with self.assertRaises(ValueError):model.cache_query(changed)
