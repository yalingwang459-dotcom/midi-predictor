import copy,unittest
import torch
from training.typed_attack_clock import decode_candidate,observed_clock_batch,ClockTypedAttackModel
from training.attack_candidate_batch import candidate_batch
from training.causal_attack_examples import next_attack_examples
from training.tests.test_causal_tie_attacks import n

class TypedClockTests(unittest.TestCase):
 def test_current_tie_or_grace_has_no_invented_onset(self):
  current=dict(pitch=60,is_grace=False,pending_tie=True,onset_quarters='0',written_duration_quarters='1')
  self.assertIsNone(decode_candidate([127,0,0,0],current,['1'],['0'])['onset_quarters'])
  current['pending_tie']=False
  self.assertEqual(decode_candidate([129,0,0,0],current,['1'],['1/2'])['onset_quarters'],'3/2')
  self.assertIsNone(decode_candidate([127,1,0,0],current,['1'],['0'])['onset_quarters'])
 def test_raw_pitch_not_clamped(self):
  with self.assertRaises(ValueError):decode_candidate([254,0,0,0],dict(pitch=127),['1'],['0'])
 def test_clock_reads_visible_events_only(self):
  events=[n(0),n(1,62),n(2,64)]
  for i,e in enumerate(events):e['bar_position_quarters']=str(i)
  rows=next_attack_examples(events,'w')['rows'];a=observed_clock_batch(rows,events);changed=copy.deepcopy(events);changed[2]['bar_position_quarters']='99'
  self.assertTrue(torch.equal(a,observed_clock_batch(rows,changed)))
 def test_clock_channel_gradients_and_padding(self):
  torch.manual_seed(17);events=[n(0),n(1,62),n(2,64)]
  for i,e in enumerate(events):e['bar_position_quarters']=str(i)
  rows=next_attack_examples(events,'w')['rows'];b=candidate_batch(rows,['1'],['0']);b['observed_clock']=observed_clock_batch(rows,events)
  model=ClockTypedAttackModel(1,1);a=model(b);sum(h.sum() for h in a).backward()
  self.assertGreater(float(model.rnn.weight_ih_l0.grad[:,-5:].abs().sum()),0)
  changed=copy.deepcopy(b);changed['observed_clock'][0,1]=99
  for x,y in zip(a,model(changed)):self.assertTrue(torch.equal(x,y))
  # Avoid a vacuous independence check caused by zero initial clock weights.
  with torch.no_grad():model.rnn.weight_ih_l0[:,-5:].fill_(.1)
  changed=copy.deepcopy(b);changed['observed_clock'][1,1].zero_()
  self.assertTrue(any(not torch.equal(x,y) for x,y in zip(model(b),model(changed))))
