import unittest
import torch
from training.joint_event_model import JointEventModel
from training.temporal_note_model import features
class JointEventTest(unittest.TestCase):
 def test_conditioning_changes_rhythm_but_not_pitch(self):
  torch.set_num_threads(1);torch.manual_seed(59);m=JointEventModel().eval();x=torch.tensor([features([(0,0,60,24,80)],[[14,0]],64)]);a=torch.tensor([[127,0,24,10]]);b=a.clone();b[0,0]=129
  with torch.no_grad():
   m.pitch_condition.weight[62].fill_(.5)
   za=m(x,a);zb=m(x,b)
  self.assertTrue(torch.equal(za[0],zb[0]));self.assertFalse(torch.equal(za[2],zb[2]));self.assertEqual([v.shape[-1] for v in za],[255,769,769,16]);self.assertEqual(len(m.norm._forward_hooks),0)
 def test_training_and_free_decoding_are_finite(self):
  torch.set_num_threads(1);m=JointEventModel();x=torch.tensor([features([(0,0,60,24,80)],[[14,0]],64)]);y=torch.tensor([[127,0,24,10]]);z=m(x,y);loss=sum(torch.nn.functional.cross_entropy(v,y[:,j]) for j,v in enumerate(z));loss.backward();self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(m.pitch_condition.weight.grad)
  m.eval()
  with torch.no_grad():self.assertTrue(all(torch.isfinite(v).all() for v in m(x)))
if __name__=='__main__':unittest.main()
