import unittest,torch
from training.causal_source_sequence import CausalSourceSequenceModel
from training.causal_pitch_class_sequence import CausalPitchClassSequenceModel,first_reference_code
class CausalPitchClassTests(unittest.TestCase):
 def features(self):
  x=torch.zeros(1,5,9);x[:,:,0]=127;x[0,0,0]=255;x[:,:,2]=.4;x[:,:,4]=1;x[:,:,5:7]=.25;x[0,:,8]=torch.tensor([0,2,4,5,7])/127;return x
 def state(self):
  torch.manual_seed(31);m=CausalSourceSequenceModel(3,3)
  with torch.no_grad():
   m.memory_code.weight.normal_()
   for h in m.memory_heads:h.weight.normal_(std=.05)
  return m.eval()
 def test_256_adapter_is_bit_exact_to_frozen_parent(self):
  old=self.state();new=CausalPitchClassSequenceModel(3,3,256).eval();new.load_state_dict(old.state_dict());x=self.features();n=torch.tensor([5])
  with torch.no_grad():
   for a,b in zip(old.sequence_logits(x,n),new.sequence_logits(x,n)):self.assertTrue(torch.equal(a,b))
  self.assertEqual(sum(p.numel() for p in old.parameters()),sum(p.numel() for p in new.parameters()))
 def test_octave_code_keeps_input_register_unchanged(self):
  x=self.features();before=x.clone();y=x.clone();y[0,2,8]+=12/127;n=torch.tensor([5]);self.assertTrue(torch.equal(first_reference_code(x,n,12),first_reference_code(y,n,12)));self.assertFalse(torch.equal(first_reference_code(x,n,256),first_reference_code(y,n,256)));self.assertTrue(torch.equal(x,before));self.assertNotEqual(float(x[0,2,8]),float(y[0,2,8]))
 def test_future_mutation_and_leading_rest_are_causal(self):
  m=CausalPitchClassSequenceModel(3,3,12).eval();m.load_state_dict(self.state().state_dict());x=self.features();y=x.clone();y[:,3:,8]=.8;n=torch.tensor([5])
  with torch.no_grad():
   for a,b in zip(m.sequence_logits(x,n),m.sequence_logits(y,n)):torch.testing.assert_close(a[:,:3],b[:,:3],rtol=0,atol=0)
   x[0,0,1]=2;y=x.clone();y[:,1:,8]=.8
   for a,b in zip(m.sequence_logits(x,n),m.sequence_logits(y,n)):torch.testing.assert_close(a[:,:1],b[:,:1],rtol=0,atol=0)
 def test_invalid_period(self):
  with self.assertRaises(ValueError):CausalPitchClassSequenceModel(3,3,24)
