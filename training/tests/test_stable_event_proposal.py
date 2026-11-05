import unittest,copy
import torch
from training.stable_event_proposal import propose,prefix_seed
class FakeModel:
 training=False
 def __call__(self,x):return [torch.zeros(1,n) for n in (128,769,769,16)]
class StableProposalTest(unittest.TestCase):
 def test_repeated_query_undo_and_global_rng_unchanged(self):
  notes=[(0,0,60,24,80)];timing=[[14,0]];original=copy.deepcopy((notes,timing));state=torch.get_rng_state().clone();a=propose(FakeModel(),notes,timing);b=propose(FakeModel(),notes,timing);self.assertEqual(a,b);self.assertTrue(torch.equal(state,torch.get_rng_state()));self.assertEqual((notes,timing),original)
  extended=notes+[a[0]];newtiming=timing+[[14,a[0][0]%96]];self.assertNotEqual(prefix_seed(notes,timing,0),prefix_seed(extended,newtiming,0));self.assertEqual(a,propose(FakeModel(),extended[:-1],newtiming[:-1]))
 def test_return_is_one_valid_event_and_original_probabilities(self):
  note,evidence=propose(FakeModel(),[(0,0,60,24,80)],[[14,0]]);self.assertEqual(len(note),5);self.assertTrue(0<=note[2]<=127 and 1<=note[3]<=96);self.assertAlmostEqual(evidence['selected_pitch_probability'],1/128);self.assertTrue(all(c['probability']==1/128 for c in evidence['pitch_candidates']))
 def test_training_model_and_overlap_rejected(self):
  m=FakeModel();m.training=True
  with self.assertRaises(ValueError):propose(m,[(0,0,60,24,80)],[[14,0]])
  with self.assertRaises(ValueError):propose(FakeModel(),[(0,0,60,24,80),(12,0,62,24,80)],[[14,0],[14,12]])
if __name__=='__main__':unittest.main()
