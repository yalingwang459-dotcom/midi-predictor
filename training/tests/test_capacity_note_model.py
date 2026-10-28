import unittest,torch
from training.capacity_note_model import CapacityNoteModel
from training.fresh_note_model import FreshNoteModel

class CapacityTests(unittest.TestCase):
 def x(self):
  x=torch.zeros(2,64,7,dtype=torch.long);x[:,:4,0]=60;x[:,:4,1]=127;x[:,:4,2]=12;x[:,:4,5]=14;x[1,3,0]=127;return x
 def test_padding_and_midi_validity_at_both_widths(self):
  x=self.x();p=x.clone();p[:,4:,0]=97;p[:,4:,5]=30
  for width in (80,160):
   m=CapacityNoteModel(width).eval()
   with torch.no_grad():a=m(x);b=m(p)
   for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-5)
   self.assertEqual([t.shape[-1] for t in a],[255,769,769,16])
   self.assertTrue(((a[0]>-1e8).sum(-1)==128).all())
 def test_shared_inputs_but_new_trainable_encoder(self):
  source=FreshNoteModel().state_dict()
  for width in (80,160):
   m=CapacityNoteModel(width,source)
   for name in ('pitch','interval','duration','gap','velocity','meter','phase','timing_projection'):
    for key,val in m.get_submodule(name).state_dict().items():torch.testing.assert_close(val,source[name+'.'+key])
   self.assertTrue(all(p.requires_grad for p in m.parameters()))
   loss=torch.nn.functional.cross_entropy(m(self.x())[0],torch.tensor([127,127]));loss.backward()
   self.assertIsNotNone(m.input_projection.weight.grad);self.assertIsNotNone(m.encoder.layers[0].self_attn.in_proj_weight.grad)
 def test_wide_projection_preserves_input_norm_and_has_more_parameters(self):
  a,b=CapacityNoteModel(80),CapacityNoteModel(160);x=torch.randn(3,80)
  torch.testing.assert_close(a.positions.square().sum(-1),b.positions.square().sum(-1))
  torch.testing.assert_close(a.input_projection(x),x)
  torch.testing.assert_close(b.input_projection(x).square().sum(-1),x.square().sum(-1))
  self.assertGreater(sum(p.numel() for p in b.parameters()),sum(p.numel() for p in a.parameters()))
 def test_invalid_width_and_empty_input(self):
  with self.assertRaises(ValueError):CapacityNoteModel(100)
  with self.assertRaises(ValueError):CapacityNoteModel()(torch.zeros(1,64,7,dtype=torch.long))
