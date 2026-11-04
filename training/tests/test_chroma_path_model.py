import unittest
import torch
from training.source_path_model import SourcePathModel,encode_events
from training.chroma_path_model import ChromaPathModel,chroma_profiles
class ChromaPathTest(unittest.TestCase):
 def test_profile_uses_relative_pitch_classes_and_durations(self):
  seq=encode_events([(0,0,60,24,80),(24,0,62,12,80)],62);p=chroma_profiles([seq])[0];self.assertAlmostEqual(float(p[10]),2/3,places=6);self.assertAlmostEqual(float(p[0]),1/3,places=6);self.assertAlmostEqual(float(p.sum()),1)
 def test_uniform_transposition_preserves_profiles(self):
  ns=[(0,0,60,24,80),(24,0,63,12,80)];shift=[(a,b,p+7,d,v) for a,b,p,d,v in ns];self.assertTrue(torch.equal(chroma_profiles([encode_events(ns,63)]),chroma_profiles([encode_events(shift,70)])))
 def test_warm_start_preserves_both_embeddings(self):
  torch.set_num_threads(1);old=SourcePathModel().eval();new=ChromaPathModel(old.state_dict()).eval();seq=encode_events([(0,0,60,24,80),(24,0,62,12,80)],62)
  with torch.no_grad():
   for side in ('context','future'):self.assertTrue(torch.allclose(old.embed([seq],side),new.embed([seq],side),atol=1e-6))
 def test_profile_maps_receive_training_gradients(self):
  torch.set_num_threads(1);m=ChromaPathModel(SourcePathModel().state_dict());a=encode_events([(0,0,60,24,80),(24,0,62,12,80)],62);b=encode_events([(0,0,64,24,80),(24,0,65,12,80)],62);loss=(m.embed([a],'context')*m.embed([b],'future')).sum();loss.backward();self.assertGreater(float(m.context_chroma.weight.grad.abs().sum()),0);self.assertGreater(float(m.future_chroma.weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
