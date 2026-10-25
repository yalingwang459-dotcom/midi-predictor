import unittest
import torch
from training.exposure_note_model import ExposureNoteModel
from training.repeat_decision_model import RepeatDecisionModel,repeat_state_features

class DecisionTests(unittest.TestCase):
 def x(self):
  x=torch.zeros(2,64,7,dtype=torch.long);x[:,:4,2]=12;x[:,:4,1]=127;x[:,:4,5]=14;x[:,:4,0]=60;x[1,0,0]=62;return x
 def test_zero_correction_preserves_all_scores(self):
  base=ExposureNoteModel().eval();x=self.x()
  for flag in (False,True):
   model=RepeatDecisionModel(base.state_dict(),flag).eval()
   for a,b in zip(base(x),model(x)):torch.testing.assert_close(a,b,atol=0,rtol=0)
 def test_only_observed_suffix_counts_and_padding_ignored(self):
  x=self.x();f=repeat_state_features(x);self.assertGreater(float(f[0,0]),float(f[1,0]));y=x.clone();y[:,4:,0]=100;torch.testing.assert_close(f,repeat_state_features(y))
  with self.assertRaises(ValueError):repeat_state_features(torch.zeros_like(x))
 def test_training_freezes_base_and_leaves_nonrepeat_order(self):
  m=RepeatDecisionModel(ExposureNoteModel().state_dict()).train();x=self.x();self.assertFalse(m.base.training)
  opt=torch.optim.SGD(m.decision.parameters(),lr=.1);loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x,True),torch.tensor([0.,1.]));loss.backward();self.assertTrue(all(p.grad is None for p in m.base.parameters()));opt.step()
  a=m.base(x)[0];b=m(x)[0];torch.testing.assert_close(a[:,:127],b[:,:127]);torch.testing.assert_close(a[:,128:],b[:,128:]);self.assertTrue(torch.isfinite(m(x,True)).all())
