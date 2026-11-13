import copy,unittest
import torch
from training.typed_attack_model import TypedAttackModel,masked_attack_loss
from training.attack_candidate_batch import candidate_batch
from training.causal_attack_examples import next_attack_examples
from training.tests.test_causal_tie_attacks import n

class TypedAttackModelTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(17);self.model=TypedAttackModel(2,2)
  self.rows=next_attack_examples([n(0),n(1,62),n(2,64)],'w')['rows']
  self.batch=candidate_batch(self.rows,['1','2'],['0','1'])
 def test_padding_and_target_changes_do_not_affect_logits(self):
  a=self.model(self.batch);b=copy.deepcopy(self.batch)
  b['pitch'][0,1]=127;b['role'][0,1]=2;b['log_written_duration'][0,1]=9
  b['labels'].fill_(0);b['label_mask'].fill_(False)
  c=self.model(b)
  for x,y in zip(a,c):self.assertTrue(torch.equal(x,y))
 def test_masked_unknown_rows_have_zero_gradient_even_invalid_placeholder(self):
  b=copy.deepcopy(self.batch);b['label_mask'][0,3]=False;b['labels'][0,3]=999
  z=self.model(b)
  for h in z:h.retain_grad()
  masked_attack_loss(z,b).backward()
  self.assertEqual(float(z[3].grad[0].abs().sum()),0);self.assertGreater(float(z[3].grad[1].abs().sum()),0)
  self.assertGreater(float(self.model.rnn.weight_ih_l0.grad.abs().sum()),0)
 def test_fully_unknown_head_is_finite_zero_gradient(self):
  b=copy.deepcopy(self.batch);b['label_mask'][:,2]=False;b['labels'][:,2]=999
  z=self.model(b);z[2].retain_grad();loss=masked_attack_loss(z,b);loss.backward()
  self.assertTrue(torch.isfinite(loss));self.assertEqual(float(z[2].grad.abs().sum()),0)
 def test_legacy_batch_rejected(self):
  b=copy.deepcopy(self.batch);b['schema']='legacy'
  with self.assertRaises(ValueError):self.model(b)
