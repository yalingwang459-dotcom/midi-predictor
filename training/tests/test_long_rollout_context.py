import copy,unittest
import torch
from training.long_rollout_context import bounded_context,rollout_states
from training.generated_teacher_context import observed_only,observed_features
from training.teacher_next_pitch import context_events
from training.tokenizer import tid,encode_events

class Spy(torch.nn.Module):
 def __init__(self):super().__init__();self.seen=[]
 def forward(self,x):
  self.seen.append(x.clone());z=[torch.zeros(1,n) for n in (255,769,769,16)]
  for a,b in zip(z,(127,0,12,10)):a[0,b]=1
  return z

class LongRolloutTests(unittest.TestCase):
 def row(self):
  t=[tid('BOS'),tid('CONDITION')]+encode_events([(i*12,0,60+i,12,80) for i in range(4)])+[tid('TARGET')]
  return dict(tokens=t+[-999],target_start=len(t),context_notes=4,observed_timing=[[14,i*12] for i in range(4)])
 def test_fully_generated_state_and_future_independence(self):
  row=self.row();before=copy.deepcopy(row);m=Spy();states=rollout_states(m,row);self.assertTrue(m.training);self.assertEqual([s['step'] for s in states],[8,16,24]);self.assertEqual(states[-1]['same_pitch_run'],25)
  self.assertEqual(row,before);row['tokens'][row['target_start']:]=['bad future']
  self.assertEqual(states,rollout_states(Spy(),row))
  for s in states:context_events(s['row']);self.assertEqual(int(torch.tensor(observed_features(s['row']))[s['row']['context_notes']-1,2]),12)
 def test_causal_clock_and_gap(self):
  states=rollout_states(Spy(),self.row(),(8,));s=states[0]['row'];self.assertEqual(s['observed_timing'][-1],[14,36]);self.assertEqual(s['context_notes'],12)
 def test_bounds_remove_old_history_without_changing_phase(self):
  notes=[(i*96,0,60,96,80) for i in range(100)];timing=[[14,0]]*100
  row,events,ts=bounded_context(notes,timing);self.assertLessEqual(len(events),64);self.assertLessEqual(events[-1][0]+events[-1][3],624);self.assertEqual(events[0][0],0);self.assertEqual(ts,[[14,0]]*len(events));context_events(row)
 def test_invalid_horizon_and_eval_mode(self):
  m=Spy().eval();rollout_states(m,self.row(),(1,));self.assertFalse(m.training)
  with self.assertRaises(ValueError):rollout_states(m,self.row(),(0,))
