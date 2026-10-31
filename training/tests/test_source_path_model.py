import unittest
import torch
from training.source_path_model import SourcePathModel,encode_events,realize_path
class SourcePathTest(unittest.TestCase):
 def test_transposition_preserves_source_structure(self):
  context=[(0,0,65,12,80)];source=[(48,0,60,24,70)];future=[(78,0,62,12,72),(90,0,64,24,75)]
  path=realize_path(context,source,future);self.assertEqual(path,[(18,0,67,12,72),(30,0,69,24,75)]);self.assertEqual(future[0][2],62)
 def test_out_of_range_rejected_without_retuning(self):
  self.assertIsNone(realize_path([(0,0,127,24,80)],[(0,0,60,24,80)],[(24,0,62,24,80)]))
 def test_relative_features_are_transposition_invariant(self):
  ns=[(0,0,60,24,80),(30,0,62,12,90)];shifted=[(a,b,p+5,d,v) for a,b,p,d,v in ns];self.assertEqual(encode_events(ns,62),encode_events(shifted,67))
 def test_embeddings_gradients_and_padding(self):
  torch.set_num_threads(1);torch.manual_seed(61);m=SourcePathModel();a=encode_events([(0,0,60,24,80)],60);b=a+a;c=m.embed([a,b],'context');f=m.embed([b,a],'future');self.assertTrue(torch.isfinite(c).all());self.assertTrue(torch.allclose(c.norm(dim=-1),torch.ones(2),atol=1e-5));(c@f.T).sum().backward();self.assertIsNotNone(m.context.weight_ih_l0.grad)
if __name__=='__main__':unittest.main()
