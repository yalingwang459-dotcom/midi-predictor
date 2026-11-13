import unittest,torch
from training.causal_source_sequence import CausalSourceSequenceModel,source_interior_labels,source_query_loss
class SourceSequenceTests(unittest.TestCase):
 def model(self):
  torch.manual_seed(19);m=CausalSourceSequenceModel(3,3)
  with torch.no_grad():
   m.memory_code.weight.normal_()
   for h in m.memory_heads:h.weight.normal_(std=.05)
  return m.eval()
 def features(self):
  x=torch.zeros(1,5,9);x[:,:,0]=127;x[0,0,0]=255;x[:,:,2]=.4;x[:,:,4]=1;x[:,:,5:7]=.25;x[0,:,8]=torch.tensor([60,62,64,65,67])/127
  return x
 def test_future_pitch_and_clock_cannot_change_earlier_queries(self):
  m=self.model();x=self.features();y=x.clone();y[:,3:,8]=.9;y[:,3:,2:8]+=1
  with torch.no_grad():
   a=m.sequence_logits(x,torch.tensor([5]));b=m.sequence_logits(y,torch.tensor([5]));p=m(x[:,:3],torch.tensor([3]))
  for h,j,last in zip(a,b,p):torch.testing.assert_close(h[:,:3],j[:,:3],rtol=0,atol=0);torch.testing.assert_close(h[:,2],last,rtol=1e-5,atol=1e-5)
 def test_no_gradient_from_later_events(self):
  m=self.model();x=self.features().requires_grad_(True);z=m.sequence_logits(x,torch.tensor([5]));z[0][0,2,120].backward();self.assertEqual(float(x.grad[:,3:].abs().sum()),0);self.assertGreater(float(x.grad[:,:3,2:].abs().sum()),0)
 def test_zero_pitch_rest_and_grace_labels_without_end(self):
  tokens=[[dict(role='note',pitch=0,written_duration_quarters='1'),dict(role='rest',pitch=None,written_duration_quarters='1/2'),dict(role='grace',pitch=2,written_duration_quarters='1/4'),dict(role='note',pitch=1,written_duration_quarters='1')]];y,stats=source_interior_labels(tokens,{'UNKNOWN':0,'1/4':1,'1':2},{'UNKNOWN':0,'0':1,'1/2':2});self.assertEqual(y[0,0].tolist(),[129,1,1,2]);self.assertEqual(y[0,2].tolist(),[126,0,2,1]);self.assertTrue((y[0,3]==-100).all());self.assertEqual(stats['supported_source_queries'],2)
 def test_unknown_timing_censored(self):
  t=[[dict(role='note',pitch=p,written_duration_quarters='7') for p in [60,62]]];y,stats=source_interior_labels(t,{'UNKNOWN':0},{'UNKNOWN':0,'0':1});self.assertTrue((y==-100).all());self.assertEqual(stats['unsupported_timing_queries'],1)
 def test_one_attack_loss_finite_and_identical(self):
  m=self.model();x=self.features()[:,:1];n=torch.tensor([1]);z=m.sequence_logits(x,n);target=torch.tensor([[127,0,1,1]]);inside=torch.full((1,1,4),-100);a=source_query_loss(z,x,n,target,inside,False);b=source_query_loss(z,x,n,target,inside,True);self.assertTrue(torch.isfinite(b));self.assertTrue(torch.equal(a,b))
