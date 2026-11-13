import copy,unittest
import torch
from training.attack_candidate_batch import candidate_batch
from training.causal_attack_examples import next_attack_examples
from training.tests.test_causal_tie_attacks import n,tie

class AttackCandidateBatchTests(unittest.TestCase):
 def test_continuation_role_is_separate_and_labels_explicit(self):
  rows=next_attack_examples([n(0),tie(0),n(1),n(2,62),n(3,64)],'w')['rows'];b=candidate_batch(rows,['1'],['0'])
  self.assertEqual(b['role'][1,:3].tolist(),[0,2,0]);self.assertEqual(b['labels'][0].tolist(),[129,0,0,0]);self.assertTrue(b['label_mask'].all())
 def test_unknown_grace_wait_is_masked_not_zero_supervision(self):
  row=next_attack_examples([n(0,d='2'),n('3/2',62,'1/4','-1/4'),n(2,64)],'w')['rows'][0]
  b=candidate_batch([row],['1/4'],['0']);self.assertEqual(b['label_mask'].tolist(),[[True,True,True,False]])
 def test_unknown_vocabulary_fails_instead_of_falling_back(self):
  rows=next_attack_examples([n(0),n(1,62)],'w')['rows']
  with self.assertRaises(KeyError):candidate_batch(rows,['2'],['0'])
 def test_future_labels_cannot_change_input_tensors(self):
  row=next_attack_examples([n(0),n(1,62)],'w')['rows'][0];other=copy.deepcopy(row);other['target']['pitch']=70;other['target']['notated_total_tied_duration_quarters']='2'
  a=candidate_batch([row],['1','2'],['0']);b=candidate_batch([other],['1','2'],['0'])
  for key in ('pitch','role','log_written_duration','lengths'):self.assertTrue(torch.equal(a[key],b[key]))
  self.assertFalse(torch.equal(a['labels'],b['labels']))
