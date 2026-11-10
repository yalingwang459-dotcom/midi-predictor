import unittest
from collections import Counter
import torch
from training.context_divergence_audit import interval_tail,absolute_distribution,probability_js,describe_forward
class ContextAuditTests(unittest.TestCase):
 def test_interval_tail_ignores_missing_and_silence(self):
  x=[[255,0],[129,0],[255,2],[127,1],[126,0]];self.assertEqual(interval_tail(x,2),(0,-1));self.assertEqual(interval_tail(x,3),(2,0,-1));self.assertIsNone(interval_tail(x,4))
 def test_absolute_alignment_respects_anchors_and_bounds(self):
  a=torch.full((255,),-100.);b=a.clone();a[129]=0;b[128]=0;p=absolute_distribution(a,60);q=absolute_distribution(b,61);self.assertEqual(int(p.argmax()),62);self.assertEqual(int(q.argmax()),62);self.assertAlmostEqual(probability_js(p,q),0,places=6);self.assertEqual(float(absolute_distribution(a,127).sum()),1.)
 def test_observer_does_not_modify_logits_or_features(self):
  x=torch.zeros(1,2,9);x[:,:,0]=127;x[:,:,8]=60/127;heads=[torch.randn(1,n) for n in [255,2,3,4]];before=[v.clone() for v in heads];original=x.clone();r,p=describe_forward(x,torch.tensor([2]),heads,{k:Counter() for k in [2,4,8]});self.assertTrue(torch.equal(x,original));self.assertTrue(all(torch.equal(a,b) for a,b in zip(heads,before)));self.assertEqual(r['anchor'],60);self.assertEqual(len(p),128)
