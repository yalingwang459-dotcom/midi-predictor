import unittest
import torch
from training.causal_event_model import CausalEventModel,event_batch
from training.temporal_note_model import features
class CausalEventTest(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_exact_shifted_source_labels_and_meter_preserved(self):
  row=dict(note_context=[(0,0,60,24,80),(30,0,62,12,88)],note_target=(42,0,64,24,96),observed_timing=[[14,0],[14,30]])
  x,y,valid=event_batch([row]);self.assertEqual(y[0,:2].tolist(),[[62,6,12,11],[64,0,24,12]]);self.assertEqual(x[0,:2,5:].tolist(),[[14,0],[14,30]]);self.assertEqual(int(valid.sum()),2)
 def test_future_note_change_cannot_change_past_logits(self):
  torch.manual_seed(69);m=CausalEventModel(160).eval();notes=[(i*24,0,60+i,24,80) for i in range(6)];timing=[[14,i*24%96] for i in range(6)];x=torch.tensor([features(notes,timing,64)]);changed=x.clone();changed[0,3:,0]=72;changed[0,3:6,1]=130
  with torch.no_grad():a=m(x,True);b=m(changed,True)
  for old,new in zip(a,b):self.assertTrue(torch.allclose(old[:,:3],new[:,:3],atol=2e-6))
 def test_full_causal_position_matches_truncated_observed_prefix(self):
  torch.manual_seed(70);m=CausalEventModel(160).eval();notes=[(i*24,0,60+i,24,80) for i in range(6)];timing=[[14,i*24%96] for i in range(6)]
  with torch.no_grad():full=m(torch.tensor([features(notes,timing,64)]),True);prefix=m(torch.tensor([features(notes[:3],timing[:3],64)]))
  for a,b in zip(full,prefix):self.assertTrue(torch.allclose(a[:,2],b,atol=2e-6))
 def test_selected_last_position_and_all_position_gradients(self):
  m=CausalEventModel(160).eval();row=dict(note_context=[(0,0,60,24,80)],note_target=(24,0,62,24,80),observed_timing=[[14,0]]);x,y,mask=event_batch([row]);all_z=m(x,True);last=m(x)
  for a,b in zip(all_z,last):self.assertTrue(torch.equal(a[:,0],b))
  loss=sum(torch.nn.functional.cross_entropy(z[:,0],y[:,0,j]) for j,z in enumerate(all_z));loss.backward();self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(m.meter.weight.grad)
if __name__=='__main__':unittest.main()
