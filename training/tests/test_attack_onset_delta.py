import copy,unittest
import torch
from training.attack_onset_delta import add_onset_labels,OnsetDeltaAttackModel,onset_attack_loss,decode_onset_candidate
from training.attack_candidate_batch import candidate_batch
from training.causal_attack_examples import next_attack_examples
from training.tests.test_causal_tie_attacks import n,tie

class AttackOnsetDeltaTests(unittest.TestCase):
 def test_pending_current_tie_needs_no_future_duration(self):
  current=dict(pitch=60,is_grace=False,pending_tie=True,onset_quarters='3',written_duration_quarters='1')
  a=decode_onset_candidate([129,0,0,0,0],current,['1'],['0'],['2'])
  current['written_duration_quarters']='99'
  self.assertEqual(a,decode_onset_candidate([129,0,0,0,0],current,['1'],['0'],['2']));self.assertEqual(a['onset_quarters'],'5')
 def test_real_tied_elapsed_time_is_not_rest(self):
  rows=next_attack_examples([n(0),tie(0),n(1),n(2,62)],'w')['rows'];batch=add_onset_labels(candidate_batch(rows,['1'],['0']),rows,['2'])
  self.assertEqual(batch['onset_labels'].tolist(),[0]);self.assertTrue(batch['onset_mask'].all());self.assertEqual(rows[0]['target_timing']['intervening_notated_silence_quarters'],'0')
 def test_unknown_grace_onset_mask_has_zero_gradient(self):
  rows=next_attack_examples([n(0,d='2'),n('3/2',62,'1/4','-1/4'),n(2,64)],'w')['rows'];b=add_onset_labels(candidate_batch(rows,['1/4','1'],['0']),rows,['1']);b['observed_clock']=torch.zeros(2,b['pitch'].shape[1],5);b['onset_labels'].fill_(999)
  model=OnsetDeltaAttackModel(2,1,1);z=model(b);z[4].retain_grad();onset_attack_loss(z,b).backward();self.assertEqual(float(z[4].grad.abs().sum()),0)
 def test_future_onset_labels_do_not_change_forward(self):
  rows=next_attack_examples([n(0),n(1,62)],'w')['rows'];b=add_onset_labels(candidate_batch(rows,['1'],['0']),rows,['1','2']);b['observed_clock']=torch.zeros(1,1,5);other=copy.deepcopy(b);other['onset_labels'].fill_(1)
  model=OnsetDeltaAttackModel(1,1,2)
  for a,c in zip(model(b),model(other)):self.assertTrue(torch.equal(a,c))
