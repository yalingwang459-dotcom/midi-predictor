import unittest,torch
from training.fresh_note_model import FreshNoteModel
from training.exposure_note_model import ExposureNoteModel

class FreshModelTests(unittest.TestCase):
 def x(self):
  x=torch.zeros(2,64,7,dtype=torch.long);x[:,:4,0]=60;x[:,:4,1]=127;x[:,:4,2]=12;x[:,:4,5]=14;x[1,3,0]=127;return x
 def test_padding_cannot_change_prediction(self):
  x=self.x();y=x.clone();y[:,4:,0]=90;y[:,4:,1]=201;y[:,4:,5]=23
  for architecture in ('gru','attention'):
   model=FreshNoteModel(architecture).eval()
   with torch.no_grad():a=model(x);b=model(y)
   for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-5)
 def test_absolute_head_maps_to_all_and_only_valid_midi(self):
  x=self.x()
  for architecture in ('gru','attention'):
   m=FreshNoteModel(architecture).eval();z=m(x)[0];last=x[torch.arange(2),(x[:,:,2]>0).sum(-1)-1,0]
   for i in range(2):
    actual=last[i]+torch.arange(255)-127;self.assertEqual(int((z[i]>-1e8).sum()),128);self.assertTrue((z[i][(actual<0)|(actual>127)]==-1e9).all());self.assertTrue(torch.isfinite(z[i]).all())
 def test_pretraining_copies_only_inputs_and_all_parameters_trainable(self):
  source=ExposureNoteModel().state_dict()
  for architecture in ('gru','attention'):
   m=FreshNoteModel(architecture,source);torch.testing.assert_close(m.pitch.weight,source['pitch.weight']);self.assertFalse(any(n.startswith('base.') for n,_ in m.named_parameters()));self.assertTrue(all(p.requires_grad for p in m.parameters()))
   x=self.x();z=m(x);loss=torch.nn.functional.cross_entropy(z[0],torch.tensor([127,127]));loss.backward();self.assertIsNotNone(m.absolute_pitch.weight.grad);self.assertTrue(any(p.grad is not None for p in m.encoder.parameters()))
 def test_empty_or_unknown_architecture_rejected(self):
  with self.assertRaises(ValueError):FreshNoteModel('other')
  for a in ('gru','attention'):
   with self.assertRaises(ValueError):FreshNoteModel(a)(torch.zeros(1,64,7,dtype=torch.long))
