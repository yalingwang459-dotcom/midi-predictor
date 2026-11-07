import unittest,copy,torch
from training.continuation_pairs import continuation_pairs
from training.contrastive_written_attack import ContrastiveWrittenModel,association_loss

def token(p):return dict(role='note',pitch=p,written_duration_quarters='1')
def rows(pitches,work='w'):
 return [dict(canonical_work=work,source_line='l',source_previous_event_index=i,source_target_event_index=i+1,observed=[token(pitches[i])],target=token(pitches[i+1]),target_intervening_timing=[]) for i in range(len(pitches)-1)]
class SourcePairs(unittest.TestCase):
 def test_real_order_transposition_and_no_tail_padding(self):
  a=continuation_pairs(rows([60,62,65,64]),3);b=continuation_pairs(rows([65,67,70,69]),3);self.assertEqual(a[0]['descriptor'],b[0]['descriptor']);self.assertEqual(a[0]['key'],b[0]['key']);self.assertEqual(a[0]['source_future_event_indices'],[1,2,3]);self.assertFalse(a[1]['valid'])
 def test_no_cross_work_or_broken_link(self):
  self.assertFalse(continuation_pairs(rows([60,61])+rows([61,62,63],'other'),2)[0]['valid']);r=rows([60,61,62]);r[1]['observed']=[token(80)]
  with self.assertRaises(ValueError):continuation_pairs(r,2)
 def test_identical_futures_are_multiple_positives(self):
  z=torch.tensor([[1.,0.],[1.,0.]],requires_grad=True);target=z.detach().clone();loss=association_loss(z,target,['a','a']);self.assertAlmostEqual(float(loss.detach()),0);self.assertTrue(torch.isfinite(loss))
 def test_source_descriptors_do_not_receive_gradient(self):
  z=torch.randn(3,4,requires_grad=True);target=torch.randn(3,4,requires_grad=True);loss=association_loss(z,target,['a','b','c']);loss.backward();self.assertIsNone(target.grad);self.assertGreater(float(z.grad.abs().sum()),0)
 def test_auxiliary_head_is_absent_from_normal_inference(self):
  torch.manual_seed(17);m=ContrastiveWrittenModel(11,6).eval();x=torch.zeros(1,2,8);x[:,:,0]=127;x[:,:,2]=1;n=torch.tensor([2]);before=m(x,n)
  with torch.no_grad():m.context_projection.weight.fill_(99);m.context_projection.bias.fill_(123)
  after=m(x,n);self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,after)))
 def test_future_change_is_only_a_label_change(self):
  a=rows([60,62,64,66]);b=copy.deepcopy(a);b[-1]['target']=token(70);self.assertEqual(a[0]['observed'],b[0]['observed']);self.assertNotEqual(continuation_pairs(a,3)[0]['descriptor'],continuation_pairs(b,3)[0]['descriptor'])
if __name__=='__main__':unittest.main()
