import unittest,torch,copy
from training.repertoire_midi_trial import expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
class RepertoireTrialTests(unittest.TestCase):
 def test_semantic_prefix_and_parent_are_preserved(self):
  old=dict(durations=['1'],waits=['0'],deltas=['1']);new=dict(durations=['1','2'],waits=['0','1'],deltas=['1','2']);m=RelativeMidiModel(1,1,1,True);state=m.state_dict();before=copy.deepcopy(state);out=expand_parent_heads(state,old,new)
  for k,v in state.items():self.assertTrue(torch.equal(v,before[k]))
  for i in (2,3,4):self.assertTrue(torch.equal(out[f'heads.{i}.weight'][:1],state[f'heads.{i}.weight']));self.assertTrue(torch.equal(out[f'heads.{i}.bias'][:1],state[f'heads.{i}.bias']));self.assertEqual(float(out[f'heads.{i}.weight'][1].abs().sum()),0);self.assertEqual(float(out[f'heads.{i}.bias'][1]),-8.)
 def test_reordering_classes_rejected(self):
  old=dict(durations=['1'],waits=['0'],deltas=['1']);new=dict(durations=['2','1'],waits=['0'],deltas=['1'])
  with self.assertRaises(ValueError):expand_parent_heads(RelativeMidiModel(1,1,1,True).state_dict(),old,new)
if __name__=='__main__':unittest.main()
