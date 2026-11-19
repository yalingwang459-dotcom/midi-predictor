import unittest,torch
from training.capacity_studio_model import CapacityStudioModel,grow_state
from training.observed_attack_progress import ObservedProgressModel
from training.midi_observation import midi_note_history
from training.persistent_attack_memory import completed_features
from training.visible_current_note import visible_vector
class CapacityTests(unittest.TestCase):
 def data(self):
  h=midi_note_history([dict(pitch=p,start_beat=i*.5,duration_beats=.5) for i,p in enumerate((60,62,64,65,67))],[4,4]);return h,completed_features(h),torch.tensor([visible_vector(e) for e in h])
 def test_growth_preserves_initial_queries(self):
  torch.manual_seed(3);a=ObservedProgressModel(3,2,3,False).eval();b=CapacityStudioModel(3,2,3,128).eval();b.load_state_dict(grow_state(a.state_dict(),b));h,seq,v=self.data()
  with torch.no_grad():
   x=a.queries(seq,[0,2,4],v);y=b.queries(seq,[0,2,4],v)
  for u,w in zip(x,y):torch.testing.assert_close(u,w,rtol=1e-5,atol=1e-5)
  self.assertGreater(float(b.rnn.weight_ih_l0[48:128].abs().sum()),0);self.assertEqual(float(b.heads[0].weight[:,48:].abs().sum()),0)
 def test_grown_incremental_cache_matches_full_rebuild(self):
  a=ObservedProgressModel(3,2,3,False).eval();b=CapacityStudioModel(3,2,3,128).eval();b.load_state_dict(grow_state(a.state_dict(),b));h,_,_=self.data()
  with torch.no_grad():
   cache,z=b.cache_init(h[:1])
   for i in range(1,len(h)):
    cache,z=b.cache_advance(cache,h[i]);_,direct=b.cache_init(h[:i+1])
    for x,y in zip(z,direct):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-5)
 def test_no_future_or_current_complete_duration_leak(self):
  b=CapacityStudioModel(3,2,3,128).eval();h,s,v=self.data();other={k:x.clone() for k,x in s.items()};other['pitch'][3:]=0;other['timing'][3:]=100;other['timing'][2,-2:]=99
  with torch.no_grad():a=b.queries(s,[2],v);z=b.queries(other,[2],v)
  self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,z)))
 def test_added_capacity_can_learn_and_shrink_is_rejected(self):
  a=ObservedProgressModel(3,2,3,False);b=CapacityStudioModel(3,2,3,128);b.load_state_dict(grow_state(a.state_dict(),b));h,s,v=self.data();opt=torch.optim.AdamW(b.parameters(),lr=.001);z=b.queries(s,[2,4],v)[0];loss=torch.nn.functional.cross_entropy(z,torch.tensor([129,129]));loss.backward();self.assertGreater(float(b.heads[0].weight.grad[:,48:].abs().sum()),0);opt.step()
  with self.assertRaises(ValueError):grow_state(b.state_dict(),CapacityStudioModel(3,2,3,48))
if __name__=='__main__':unittest.main()
