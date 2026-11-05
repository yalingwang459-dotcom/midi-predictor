import unittest
import torch
from training.decoder_probe import choose,event_choices
class DecoderProbeTest(unittest.TestCase):
 def test_sampling_preserves_logits_and_is_reproducible(self):
  logits=torch.tensor([1.,2.,3.]);copy=logits.clone();a=torch.Generator().manual_seed(72);b=torch.Generator().manual_seed(72);self.assertEqual([choose(logits,a) for _ in range(20)],[choose(logits,b) for _ in range(20)]);self.assertTrue(torch.equal(copy,logits))
 def test_repetition_is_not_masked(self):
  x=torch.full((128,),float('-inf'));x[77]=0.;g=torch.Generator().manual_seed(0);self.assertEqual([choose(x,g) for _ in range(24)],[77]*24)
 def test_original_probabilities_guide_draws(self):
  logits=torch.tensor([.1,.2,.7]).log();g=torch.Generator().manual_seed(72);samples=torch.tensor([choose(logits,g) for _ in range(5000)]);frequency=torch.bincount(samples,minlength=3)/5000;self.assertTrue(torch.allclose(frequency,logits.exp(),atol=.025))
 def test_event_domains_identical_to_legal_greedy_codec(self):
  z=[torch.zeros(1,n) for n in (128,769,769,16)];g=torch.Generator().manual_seed(72)
  for mode in ('greedy','pitch_sample','event_sample'):
   p,gap,dur,v=event_choices(z,mode,g);self.assertTrue(0<=p<=127 and 0<=gap<=48 and 1<=dur<=96 and 1<=v<=127)
 def test_invalid_distribution_rejected(self):
  with self.assertRaises(ValueError):choose(torch.full((3,),float('-inf')),torch.Generator())
if __name__=='__main__':unittest.main()
