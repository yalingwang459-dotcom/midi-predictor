import copy,unittest
import torch
from training.attack_timeline import source_timeline,timeline_batch,append_generated,TimelineAttackModel,timeline_rollout
from training.tests.test_causal_tie_attacks import n,tie

def clock(events):
 for e in events:
  e['bar_position_quarters']=str(e['onset_quarters'])
 return events
class AttackTimelineTests(unittest.TestCase):
 def test_tied_and_flat_source_have_identical_input(self):
  a=source_timeline(clock([n(0,d='2'),n(2,62)]));b=source_timeline(clock([n(0),tie(0),n(1),n(2,62)]));self.assertEqual(a,b)
  self.assertNotIn('duration',str(timeline_batch([a])))
 def test_generated_and_source_path_match(self):
  source=source_timeline(clock([n(0),n(1,62),n(2,64)]));history=source[:1]
  for e in source[1:]:history=append_generated(history,e)
  for k,v in timeline_batch([source]).items():
   if torch.is_tensor(v):self.assertTrue(torch.equal(v,timeline_batch([history])[k]))
 def test_future_removal_and_duration_mutation_leave_visible_input(self):
  a=clock([n(0),n(1,62),n(2,64)]);b=copy.deepcopy(a);b[2]['pitch_midi']=75;b[2]['duration_quarters']='8'
  self.assertEqual(source_timeline(a)[:2],source_timeline(b[:2]))
 def test_model_uses_timing_and_never_labels(self):
  h=source_timeline(clock([n(0),n(1,62)]));b=timeline_batch([h]);model=TimelineAttackModel(1,1,2);a=model(b);changed=copy.deepcopy(b);changed['labels']=torch.tensor([999]);
  for x,y in zip(a,model(changed)):self.assertTrue(torch.equal(x,y))
  sum(x.sum() for x in a).backward();self.assertGreater(float(model.rnn.weight_ih_l0.grad[:,-7:].abs().sum()),0)
 def test_rollout_uses_same_timeline_schema_and_keeps_repeats(self):
  from training.tests.test_typed_attack_rollout import FixedHeads
  model=FixedHeads([127,0,0,0,0]);h=source_timeline(clock([n(0)]));r=timeline_rollout(model,h,['1','2'],['0','1'],['1','2'],24)
  self.assertEqual(r['stop'],'horizon_completed');self.assertEqual(len(r['events']),24);self.assertEqual({e['pitch'] for e in r['events']},{60});self.assertEqual(model.calls[-1]['schema'],'attack_timeline_v1');self.assertNotIn('log_written_duration',model.calls[-1]);self.assertEqual(len(h),1)
