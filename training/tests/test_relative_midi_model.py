import unittest,torch,copy
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history
class RelativeMidiTests(unittest.TestCase):
 def histories(self,pitches):return midi_note_history([dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(pitches)],[4,4])
 def test_transposition_invariance_and_singleton_no_fake_pitch(self):
  m=RelativeMidiModel(3,2,4,True).eval()
  for p in ([60],[60,62,60,67]):
   a=m.cache_init(self.histories(p))[1];b=m.cache_init(self.histories([v+7 for v in p]))[1]
   for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
 def test_batch_boundaries_and_gradient_match_runtime(self):
  torch.manual_seed(203);m=RelativeMidiModel(3,2,4,True);other=copy.deepcopy(m);hs=[self.histories(p) for p in ([10,12,10],[90],[60,59,64,67])];a=query_histories(m,[prepare_history(h) for h in hs]);rows=[other.cache_init(h)[1] for h in hs];b=[torch.cat([r[k] for r in rows]) for k in range(5)]
  for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
  sum(x.square().sum() for x in a).backward();sum(y.square().sum() for y in b).backward()
  for x,y in zip(m.parameters(),other.parameters()):
   if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=2e-5)
 def test_cache_advance_matches_rebuild_and_equal_parameter_counts(self):
  hs=self.histories([60,62,65]);m=RelativeMidiModel(3,2,4,True);a=RelativeMidiModel(3,2,4,False);self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in a.parameters()));cache,_=m.cache_init(hs[:2]);_,actual=m.cache_advance(cache,hs[2]);_,expected=m.cache_init(hs)
  for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
 def test_future_source_pitches_cannot_change_current_query(self):
  from training.persistent_attack_memory import completed_features
  from training.visible_current_note import visible_vector
  h=self.histories([60,62,65,67]);seq=completed_features(h);visible=torch.tensor([visible_vector(e) for e in h]);m=RelativeMidiModel(3,2,4,True);a=m.queries(seq,[1],visible);seq['pitch'][2:]=10;b=m.queries(seq,[1],visible)
  for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
if __name__=='__main__':unittest.main()
