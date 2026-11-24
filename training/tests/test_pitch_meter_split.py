import unittest,torch
from training.pitch_meter_split import PitchMeterSplitModel,split_parent,split_query_histories
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history
from training.batched_midi_queries import prepare_history
class PitchMeterSplitTest(unittest.TestCase):
 def notes(self,p):return [dict(pitch=x,start_beat=i*.5,duration_beats=.5,velocity=80) for i,x in enumerate(p)]
 def setup_models(self):
  torch.manual_seed(11);parent=RelativeMidiModel(2,2,2,True).eval();a=PitchMeterSplitModel(2,2,2,False).eval();b=PitchMeterSplitModel(2,2,2,True).eval();a.load_state_dict(split_parent(parent.state_dict()));b.load_state_dict(a.state_dict());return parent,a,b
 def test_initial_arms_identical_and_timing_heads_preserve_parent(self):
  parent,a,b=self.setup_models();h=midi_note_history(self.notes([60,62,62,62]),[4,4]);za=a.cache_init(h)[1];zb=b.cache_init(h)[1];zp=parent.cache_init(h)[1]
  for x,y in zip(za,zb):torch.testing.assert_close(x,y,rtol=0,atol=0)
  for x,y in zip(za[1:],zp[1:]):torch.testing.assert_close(x,y,rtol=0,atol=0)
 def test_blind_pitch_invariance_is_structural_and_timing_keeps_meter(self):
  _,a,b=self.setup_models()
  with torch.no_grad():b.pitch_rnn.weight_ih_l0[:,26:31].fill_(.4)
  ns=self.notes([60,62,64,64,64]);z4=b.cache_init(midi_note_history(ns,[4,4]))[1];z6=b.cache_init(midi_note_history(ns,[6,8]))[1];torch.testing.assert_close(z4[0],z6[0],rtol=0,atol=0);self.assertTrue(any(not torch.equal(x,y) for x,y in zip(z4[1:],z6[1:])))
 def test_batch_and_cached_queries_match_full_rebuild(self):
  _,a,b=self.setup_models();histories=[midi_note_history(self.notes(p),[4,4]) for p in ([60]*8,[60]*3,[61,62,64,65])]
  for model in (a,b):
   z=split_query_histories(model,[prepare_history(h) for h in histories])
   for i,h in enumerate(histories):
    cache,q=model.cache_init(h[:1])
    for e in h[1:]:cache,q=model.cache_advance(cache,e)
    full=model.cache_init(h)[1]
    for x,y,zz in zip(z,q,full):torch.testing.assert_close(x[i],y[0],rtol=1e-5,atol=1e-6);torch.testing.assert_close(y,zz,rtol=1e-5,atol=1e-6)
 def test_source_queries_cannot_read_later_notes(self):
  from training.persistent_attack_memory import completed_features
  from training.visible_current_note import visible_vector
  _,a,b=self.setup_models();notes=self.notes([60,62,64,65,67,69]);future=[dict(n) for n in notes]
  for n in future[3:]:n.update(pitch=90,duration_beats=.25)
  h=midi_note_history(notes,[4,4]);hh=midi_note_history(future,[4,4])
  for model in (a,b):
   z=model.queries(completed_features(h),[2],torch.tensor([visible_vector(e) for e in h]));zz=model.queries(completed_features(hh),[2],torch.tensor([visible_vector(e) for e in hh]))
   for x,y in zip(z,zz):torch.testing.assert_close(x,y,rtol=0,atol=0)
 def test_feature_removal_does_not_remove_note_timing_or_visible_duration(self):
  _,a,b=self.setup_models();x=torch.randn(7,36);out=b.pitch_input(x);self.assertTrue(torch.equal(out[:,:26],x[:,:26]));self.assertTrue(torch.equal(out[:,31:],x[:,31:]));self.assertEqual(float(out[:,26:31].abs().sum()),0.)
