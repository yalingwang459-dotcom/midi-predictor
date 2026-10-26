"""Representation comparison keeps shared encoder and all 128 legal candidates."""
import unittest
import torch
from training.fresh_note_model import FreshNoteModel

class PitchRepresentationTests(unittest.TestCase):
 def test_relative_head_keeps_scores_and_masks_only_midi_range(self):
  torch.set_num_threads(1)
  m=FreshNoteModel(pitch_representation='relative').eval()
  with torch.no_grad():
   m.absolute_pitch.weight.zero_();m.absolute_pitch.bias.copy_(torch.arange(255).float())
   for last in (0,60,127):
    x=torch.zeros(1,64,7,dtype=torch.long);x[0,0]=torch.tensor([last,127,12,0,8,14,0]);scores=m(x)[0][0];pitches=last+torch.arange(255)-127;valid=(pitches>=0)&(pitches<=127)
    self.assertEqual(int(valid.sum()),128);torch.testing.assert_close(scores[valid],torch.arange(255).float()[valid]);self.assertTrue((scores[~valid]==-1e9).all())
 def test_loading_shared_state_never_copies_pitch_head(self):
  a=FreshNoteModel();r=FreshNoteModel(pitch_representation='relative');shared={k:v for k,v in a.state_dict().items() if not k.startswith('absolute_pitch.')};result=r.load_state_dict(shared,strict=False)
  self.assertEqual(set(result.missing_keys),{'absolute_pitch.weight','absolute_pitch.bias'})
  for key,value in shared.items():torch.testing.assert_close(r.state_dict()[key],value)
 def test_unknown_representation_rejected(self):
  with self.assertRaises(ValueError):FreshNoteModel(pitch_representation='other')

 def test_relative_training_updates_encoder_and_head(self):
  m=FreshNoteModel(pitch_representation='relative')
  x=torch.zeros(1,64,7,dtype=torch.long);x[0,0]=torch.tensor([60,127,12,0,8,14,0])
  torch.nn.functional.cross_entropy(m(x)[0],torch.tensor([129])).backward()
  self.assertGreater(float(m.absolute_pitch.weight.grad.abs().sum()),0)
  self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in m.encoder.parameters()))
