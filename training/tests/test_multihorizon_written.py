import unittest,torch
from training.multihorizon_written import future_targets,MultiHorizonWrittenModel

def t(p):return dict(role='note',pitch=p,written_duration_quarters='1')
def rows(pitches,work='w'):
 return [dict(canonical_work=work,source_line='l',source_previous_event_index=i,source_target_event_index=i+1,observed=[t(pitches[i])],target=t(pitches[i+1])) for i in range(len(pitches)-1)]
class MultiHorizon(unittest.TestCase):
 def test_exact_future_offsets_and_tail_mask(self):
  r=rows([60,61,63,66,70,71,72,73,74]);labels=future_targets(r)
  self.assertEqual(labels[0],([130,137,141],[True,True,True]));self.assertEqual(labels[-1][1],[False,False,False])
 def test_no_cross_work_and_broken_link_rejected(self):
  r=rows([60,61])+rows([61,62],'other');self.assertEqual(future_targets(r)[0][1],[False]*3)
  r=rows([60,61,62]);r[1]['observed']=[t(80)]
  with self.assertRaises(ValueError):future_targets(r)
 def test_future_is_labels_only(self):
  a=rows([60,61,62,63]);b=rows([60,61,80,81]);self.assertEqual(a[0]['observed'],b[0]['observed']);self.assertNotEqual(future_targets(a)[0],future_targets(b)[0])
 def test_auxiliary_heads_do_not_enter_inference(self):
  torch.manual_seed(1);m=MultiHorizonWrittenModel(3,3).eval();x=torch.tensor([[[127.,0.,1.]]]);n=torch.tensor([1]);before=m(x,n)
  with torch.no_grad():
   for head in m.future_heads:head.weight.fill_(123);head.bias.fill_(99)
  after=m(x,n)
  for a,b in zip(before,after):self.assertTrue(torch.equal(a,b))
if __name__=='__main__':unittest.main()
