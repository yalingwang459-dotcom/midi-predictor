import unittest,torch
from training.relative_pitch_code import RelativePitchCodeModel
from training.relative_timing_expansion import expand_relative_state
class RelativeTimingExpansionTests(unittest.TestCase):
 def test_all_semantic_rows_and_nonheads_preserved(self):
  torch.manual_seed(5);state=RelativePitchCodeModel(2,2,'wide').state_dict()
  for prefix in ['heads','memory_heads']:
   for h in [2,3]:state[f'{prefix}.{h}.weight'].fill_(3);state[f'{prefix}.{h}.bias'].fill_(2)
  out=expand_relative_state(state,['UNKNOWN','1'],['UNKNOWN','0'],['UNKNOWN','1/2','1'],['UNKNOWN','1','0']).state_dict()
  for prefix in ['heads','memory_heads']:
   for h in [2,3]:
    self.assertTrue(torch.equal(out[f'{prefix}.{h}.weight'][2],state[f'{prefix}.{h}.weight'][1]));self.assertEqual(float(out[f'{prefix}.{h}.weight'][1].abs().sum()),0)
  self.assertTrue(torch.equal(state['memory_code.weight'],out['memory_code.weight']))
 def test_no_removed_class(self):
  state=RelativePitchCodeModel(2,2,'wide').state_dict()
  with self.assertRaises(ValueError):expand_relative_state(state,['UNKNOWN','1'],['UNKNOWN','0'],['UNKNOWN'],['UNKNOWN','0'])
