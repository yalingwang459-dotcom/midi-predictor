import unittest,copy,torch
from training.forecast_midi_model import ForecastMidiModel,expand_forecast_parent,forecast_labels,forecast_loss
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history
class ForecastTests(unittest.TestCase):
 def history(self):return midi_note_history([dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate((60,62,65,64))],[4,4])
 def test_parent_initial_outputs_equal_and_both_arms_match(self):
  torch.manual_seed(214);parent=RelativeMidiModel(3,2,4,True);h=self.history();_,expected=parent.cache_init(h)
  for active in (False,True):
   m=ForecastMidiModel(3,2,4,active);m.load_state_dict(expand_forecast_parent(parent.state_dict(),m));_,actual=m.cache_init(h)
   for a,b in zip(actual,expected):self.assertTrue(torch.equal(a,b))
 def test_cache_batch_and_future_metadata_independence(self):
  m=ForecastMidiModel(3,2,4,True);h=self.history()
  with torch.no_grad():
   for layer in m.forecast_readouts:layer.weight.normal_(std=.03)
  actual=m.event_logits(query_histories(m,[prepare_history(h[:2]),prepare_history(h)]));expected=[m.cache_init(h[:2])[1],m.cache_init(h)[1]]
  for k,a in enumerate(actual):torch.testing.assert_close(a,torch.cat([x[k] for x in expected]),atol=1e-6,rtol=1e-5)
  cache,_=m.cache_init(h[:3]);_,a=m.cache_advance(cache,h[-1]);_,b=m.cache_init(h)
  for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
  from training.persistent_attack_memory import completed_features
  from training.visible_current_note import visible_vector
  sequence=completed_features(h);visible=torch.tensor([visible_vector(e) for e in h]);a=m.queries(sequence,[1],visible);sequence['pitch'][2:]=100;visible[2:]=100;b=m.queries(sequence,[1],visible)
  for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
 def test_forecast_labels_boundaries_and_gradient_into_own_forecast(self):
  line=dict(notes=[dict(pitch=60+i) for i in range(10)]);target,mask=forecast_labels(line,[0,1,2,8]);self.assertEqual(target.tolist(),[135,135,-100,-100]);self.assertEqual(mask.tolist(),[True,True,False,False]);m=ForecastMidiModel(3,2,4,True)
  with torch.no_grad():m.forecast_readouts[0].weight.normal_(std=.1)
  raw=query_histories(m,[prepare_history(self.history())]);events=m.event_logits(raw);events[0][0,127].backward();self.assertGreater(float(m.heads[5].weight.grad.abs().sum()),0);self.assertGreater(float(m.forecast_embedding.grad.abs().sum()),0)
 def test_constant_control_is_context_independent_in_plan_branch(self):
  m=ForecastMidiModel(3,2,4,False)
  with torch.no_grad():m.forecast_readouts[0].weight.normal_()
  raw=[torch.randn(2,n) for n in (255,2,3,2,4,255)];a=m.event_logits(raw);raw[5]=torch.randn(2,255)*10;b=m.event_logits(raw)
  for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
if __name__=='__main__':unittest.main()
