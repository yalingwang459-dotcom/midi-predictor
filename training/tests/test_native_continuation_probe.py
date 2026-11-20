import copy,unittest,torch
from training.native_continuation_probe import probe,project_limit
from training.relative_midi_model import RelativeMidiModel
class ConstantModel:
 def cache_init(self,h):
  z=[torch.zeros(1,n) for n in (255,2,1,1,1)];z[0][0,127]=1;return dict(event=h[-1],history=h),z
 def cache_advance(self,c,e):return self.cache_init(c['history']+[e])
class NativeProbeTests(unittest.TestCase):
 def notes(self,start=0):return [dict(pitch=60,start_beat=start,duration_beats=.5,velocity=80)]
 def test_meter_specific_bounds_no_clipping_and_no_repeat_repair(self):
  v=dict(durations=['1/2'],waits=['0'],deltas=['1/2']);a=probe(ConstantModel(),self.notes(95.5),[3,8],v,steps=2);self.assertEqual(a['generated_count'],0);self.assertIn('64bar',a['stop']);b=probe(ConstantModel(),self.notes(95.5),[4,4],v,steps=4);self.assertEqual(b['pitches'],[60]*4);self.assertTrue(b['same4']);self.assertEqual(project_limit([3,8]),96);c=probe(ConstantModel(),self.notes(300),[9,4],v,steps=2);self.assertEqual(c['generated_count'],2)
 def test_prefix_not_mutated_and_real_cache_matches_rebuild(self):
  torch.manual_seed(212);m=RelativeMidiModel(2,1,2,True).eval()
  with torch.no_grad():m.heads[0].weight.zero_();m.heads[0].bias.fill_(-3);m.heads[0].bias[127]=3;m.heads[1].weight.zero_();m.heads[1].bias[:]=torch.tensor([3.,-3.])
  notes=[dict(pitch=60+i%7,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(70)];before=copy.deepcopy(notes)
  with torch.no_grad():out=probe(m,notes,[4,4],dict(durations=['1/4','1/2'],waits=['0'],deltas=['1/4','1/2']),steps=4,check_steps=(0,1,2,3))
  self.assertEqual(notes,before);self.assertEqual(out['generated_count'],4);self.assertEqual(out['cache_argmax_mismatches'],0);self.assertLess(out['max_cache_logit_error'],1e-5)
if __name__=='__main__':unittest.main()
