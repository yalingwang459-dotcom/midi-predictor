import unittest,torch
from training.wider_relative_midi_model import WiderRelativeMidiModel
from training.relative_midi_model import RelativeMidiModel
from training.capacity_studio_model import grow_state
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history
class WiderRelativeTests(unittest.TestCase):
 def history(self):return midi_note_history([dict(pitch=60+i%7,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(40)],[4,4])
 def test_warm_growth_and_runtime_batch_cache_equivalence(self):
  torch.manual_seed(216);parent=RelativeMidiModel(3,2,4,True).eval();m=WiderRelativeMidiModel(3,2,4,192).eval();m.load_state_dict(grow_state(parent.state_dict(),m));h=self.history()
  with torch.no_grad():
   _,a=parent.cache_init(h);cache,b=m.cache_init(h)
   for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
   c=query_histories(m,[prepare_history(h)])
   for x,y in zip(b,c):torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
   first,_=m.cache_init(h[:-1]);_,a=m.cache_advance(first,h[-1])
   for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
 def test_new_units_receive_event_gradient_without_forced_notes(self):
  torch.manual_seed(217);parent=RelativeMidiModel(3,2,4,True);m=WiderRelativeMidiModel(3,2,4,192);m.load_state_dict(grow_state(parent.state_dict(),m));h=self.history();z=query_histories(m,[prepare_history(h)])[0];torch.nn.functional.cross_entropy(z,torch.tensor([127])).backward();self.assertGreater(float(m.heads[0].weight.grad[:,48:].abs().sum()),0)
if __name__=='__main__':unittest.main()
