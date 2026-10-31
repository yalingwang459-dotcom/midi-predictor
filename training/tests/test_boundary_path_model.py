import unittest
import torch
from training.source_path_model import SourcePathModel,encode_events
from training.boundary_path_model import BoundaryPathModel
class BoundaryPathTest(unittest.TestCase):
 def test_warm_start_preserves_original_embeddings(self):
  torch.set_num_threads(1);torch.manual_seed(65);old=SourcePathModel().eval();new=BoundaryPathModel(old.state_dict()).eval();a=encode_events([(0,0,60,24,80),(24,0,62,12,90)],60);b=encode_events([(0,0,60,24,80)],60)
  with torch.no_grad():
   for side in ('context','future'):self.assertTrue(torch.allclose(old.embed([a,b],side),new.embed([a,b],side),atol=1e-6))
 def test_reverse_candidate_information_can_be_learned(self):
  torch.set_num_threads(1);m=BoundaryPathModel(SourcePathModel().state_dict());a=encode_events([(0,0,60,24,80),(24,0,62,12,90)],60);b=encode_events([(0,0,64,24,80),(24,0,60,12,90)],60);z=m.embed([a,b],'future');z[:,0].sum().backward();self.assertGreater(float(m.fproj_pair.weight.grad[:,64:].abs().sum()),0)
 def test_candidate_encoder_handles_variable_lengths(self):
  torch.set_num_threads(1);m=BoundaryPathModel(SourcePathModel().state_dict()).eval();a=encode_events([(i*24,0,60+i%5,24,80) for i in range(32)],60)
  with torch.no_grad():z=m.embed([a,a[:1]],'future')
  self.assertEqual(z.shape,(2,64));self.assertTrue(torch.isfinite(z).all());self.assertTrue(torch.allclose(z.norm(dim=-1),torch.ones(2),atol=1e-5))
if __name__=='__main__':unittest.main()
