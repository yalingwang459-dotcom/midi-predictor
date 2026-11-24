import unittest,torch
from training.repeat_run_midi_model import RepeatRunMidiModel,neutral_parent,run_features,NORMALIZER
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history
from training.batched_midi_queries import prepare_history,query_histories
class RepeatRunTest(unittest.TestCase):
 def notes(self,p):return [dict(pitch=x,start_beat=i*.5,duration_beats=.5,velocity=80) for i,x in enumerate(p)]
 def model(self,enabled):return RepeatRunMidiModel(2,2,2,enabled).eval()
 def test_neutral_initialization_preserves_all_parent_logits(self):
  torch.manual_seed(7);parent=RelativeMidiModel(2,2,2,True).eval();m=self.model(True);m.load_state_dict(neutral_parent(parent.state_dict()));h=midi_note_history(self.notes([60]*12),[4,4])
  for a,b in zip(parent.cache_init(h)[1],m.cache_init(h)[1]):torch.testing.assert_close(a,b,rtol=0,atol=0)
 def test_cached_repeat_count_matches_full_rebuild_after_learning(self):
  torch.manual_seed(8);m=self.model(True);notes=self.notes([60]*12+[62]*4+[60]);cache,z=m.cache_init(midi_note_history(notes[:1],[4,4]))
  for i in range(1,len(notes)):
   event=midi_note_history(notes[i-1:i+1],[4,4])[-1];cache,z=m.cache_advance(cache,event);_,full=m.cache_init(midi_note_history(notes[:i+1],[4,4]))
   for a,b in zip(z,full):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
 def test_batch_boundaries_and_suffixes_reset_visible_count(self):
  from training.batched_midi_queries import prepare_history
  torch.manual_seed(9);m=self.model(True);histories=[midi_note_history(self.notes(p),[4,4]) for p in ([60]*8,[60]*3,[60,65,65])];z=query_histories(m,[prepare_history(h) for h in histories])
  for i,h in enumerate(histories):
   _,full=m.cache_init(h)
   for a,b in zip(z,full):torch.testing.assert_close(a[i],b[0],rtol=1e-5,atol=1e-6)
 def test_no_target_access_and_no_hard_repeat_cap(self):
  from training.persistent_attack_memory import completed_features
  h=midi_note_history(self.notes([60]*40),[4,4]);v=run_features(completed_features(h));self.assertAlmostEqual(float(v[-1]),__import__('math').log(40)/NORMALIZER,places=6);self.assertGreater(float(v[-1]),float(v[-2]))
 def test_pitch_change_resets_cue(self):
  from training.persistent_attack_memory import completed_features
  h=midi_note_history(self.notes([60,60,60,62]),[4,4]);v=run_features(completed_features(h));self.assertEqual(float(v[0]),0.);self.assertEqual(float(v[-1]),0.)
