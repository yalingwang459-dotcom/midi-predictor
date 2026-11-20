import unittest,copy,torch
from training.contour_midi_model import ContourMidiModel,contour_features,expand_contour_parent
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history
class ContourTests(unittest.TestCase):
 def history(self,p):return midi_note_history([dict(pitch=v,start_beat=i*.5,duration_beats=.5,velocity=80) for i,v in enumerate(p)],[4,4])
 def test_prefix_causal_and_transposition_invariant(self):
  h=self.history([60,62,61,65]);a=prepare_history(h);z=contour_features(a['sequence']);torch.testing.assert_close(z,contour_features(prepare_history(self.history([67,69,68,72]))['sequence']));a['sequence']['pitch'][2:]=5;self.assertTrue(torch.equal(z[:2],contour_features(a['sequence'])[:2]));self.assertTrue(torch.equal(z[:1],contour_features(prepare_history(h[:1])['sequence'])))
 def test_warm_initial_outputs_and_same_parameter_counts(self):
  torch.manual_seed(204);old=RelativeMidiModel(3,2,4,True);models=[ContourMidiModel(3,2,4,b) for b in (False,True)];h=self.history([60,62,61,65]);_,expected=old.cache_init(h)
  for m in models:
   m.load_state_dict(expand_contour_parent(old.state_dict()));_,actual=m.cache_init(h)
   for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
  self.assertEqual(sum(p.numel() for p in models[0].parameters()),sum(p.numel() for p in models[1].parameters()))
 def test_batch_gradient_and_cache_advance_match(self):
  torch.manual_seed(204);m=ContourMidiModel(3,2,4,True);other=copy.deepcopy(m);hs=[self.history(p) for p in ([10,12,11],[90],[60,62,65,67])];a=query_histories(m,[prepare_history(h) for h in hs]);rows=[other.cache_init(h)[1] for h in hs];b=[torch.cat([r[k] for r in rows]) for k in range(5)]
  for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
  sum(x.square().sum() for x in a).backward();sum(x.square().sum() for x in b).backward()
  for x,y in zip(m.parameters(),other.parameters()):
   if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,atol=2e-5,rtol=1e-4)
  cache,_=m.cache_init(hs[-1][:2]);cache,_=m.cache_advance(cache,hs[-1][2]);_,actual=m.cache_advance(cache,hs[-1][3]);_,expected=m.cache_init(hs[-1])
  for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
if __name__=='__main__':unittest.main()
