import unittest
import torch
from training.relative_pitch_code import pitch_code,upgrade,RelativePitchCodeModel
from training.residual_prefix_memory import ResidualPrefixModel

class RelativePitchCodeTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(17);self.x=torch.zeros(2,4,9);self.x[:,:,0]=127;self.x[:,:,8]=torch.tensor([[60,64,67,72],[48,52,55,60]])/127.;self.n=torch.tensor([4,4])
 def test_all_midi_values_roundtrip(self):
  p=torch.arange(128,dtype=torch.float32);self.assertTrue(torch.equal(torch.round((p/127)*127),p))
 def test_transposition_invariance_and_octave_alias(self):
  for encoding in ('wide','octave'):self.assertTrue(torch.equal(*pitch_code(self.x,self.n,encoding).unbind()))
  x=self.x.clone();x[0,0,8]=72/127.
  self.assertTrue(torch.equal(pitch_code(x,self.n,'octave')[0,0],pitch_code(self.x,self.n,'octave')[0,0]))
  self.assertFalse(torch.equal(pitch_code(x,self.n,'wide')[0,0],pitch_code(self.x,self.n,'wide')[0,0]))
 def test_padding_and_silence_zero_and_first_attack_not_missing(self):
  x=self.x.clone();x[0,1,1]=2;x[0,1,8]=0;x[1,3,:]=1000;n=torch.tensor([4,3]);x[0,0,0]=255
  for mode in ('wide','octave'):
   c=pitch_code(x,n,mode);self.assertTrue(torch.equal(c[0,1],torch.zeros(2)));self.assertTrue(torch.equal(c[1,3],torch.zeros(2)));self.assertAlmostEqual(float(c[0,0].square().sum()),1.,places=6)
 def test_exact_original_function_with_zero_projection(self):
  base=ResidualPrefixModel(4,3,'history')
  # Exercise a trained/nonzero memory output, not only zero final heads.
  for head in base.memory_heads:torch.nn.init.normal_(head.weight,std=.02)
  for mode in ('wide','octave'):
   m=upgrade(base.state_dict(),4,3,mode)
   for a,b in zip(m(self.x,self.n),base(self.x,self.n)):self.assertTrue(torch.equal(a,b))
 def test_learned_branch_padding_cannot_change_active_output(self):
  m=RelativePitchCodeModel(4,3,'octave');torch.nn.init.normal_(m.memory_code.weight,std=.1)
  for head in m.memory_heads:torch.nn.init.normal_(head.weight,std=.02)
  x=self.x.clone();n=torch.tensor([3,4]);changed=x.clone();changed[0,3,2:]=1000;changed[0,3,0]=253;changed[0,3,1]=5
  for a,b in zip(m(x,n),m(changed,n)):self.assertTrue(torch.equal(a,b))
 def test_code_projection_receives_gradient(self):
  m=RelativePitchCodeModel(4,3,'octave')
  for head in m.memory_heads:torch.nn.init.normal_(head.weight,std=.02)
  m(self.x,self.n)[0].square().mean().backward();self.assertGreater(float(m.memory_code.weight.grad.abs().sum()),0)
 def test_reject_invalid_encoding_length_and_terminal_silence(self):
  for mode in ('bad',):
   with self.assertRaises(ValueError):pitch_code(self.x,self.n,mode)
  with self.assertRaises(ValueError):pitch_code(self.x,torch.tensor([0,4]),'wide')
  x=self.x.clone();x[0,-1,1]=2
  with self.assertRaises(ValueError):pitch_code(x,self.n,'wide')
