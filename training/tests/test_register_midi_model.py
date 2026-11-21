import unittest,torch
from training.register_midi_model import RegisterMidiModel,register_parent
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history
from training.batched_midi_queries import prepare_history,query_histories
from training.persistent_attack_memory import completed_features
class RegisterMidiTests(unittest.TestCase):
 def history(self,shift=0):return midi_note_history([dict(pitch=60+i%7+shift,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(20)],[4,4])
 def test_initial_output_preserved_and_register_is_only_new_channel(self):
  torch.manual_seed(231);old=RelativeMidiModel(3,2,4,True).eval();m=RegisterMidiModel(3,2,4,True).eval();m.load_state_dict(register_parent(old.state_dict()));a=old.embed(completed_features(self.history()));b=m.embed(completed_features(self.history()));torch.testing.assert_close(a[:,:35],b[:,:35]);_,x=old.cache_init(self.history());_,y=m.cache_init(self.history())
  for p,q in zip(x,y):torch.testing.assert_close(p,q)
  high=m.embed(completed_features(self.history(12)));torch.testing.assert_close(b[:,:35],high[:,:35]);torch.testing.assert_close(high[:,35]-b[:,35],torch.full((20,),12/63.5))
 def test_batch_incremental_and_full_cache_and_gradient(self):
  m=RegisterMidiModel(3,2,4,True);h=self.history();c,a=m.cache_init(h[:-1]);_,b=m.cache_advance(c,h[-1]);_,z=m.cache_init(h);q=query_histories(m,[prepare_history(h)])
  for x,y,t in zip(b,z,q):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5);torch.testing.assert_close(y,t,atol=1e-6,rtol=1e-5)
  sum(t.sum() for t in q).backward();self.assertGreater(float(m.rnn.weight_ih_l0.grad[:,35].abs().sum()),0)
if __name__=='__main__':unittest.main()
