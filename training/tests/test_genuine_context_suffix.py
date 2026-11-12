import copy,unittest
import torch
from training.adjacent_written_attack import adjacent_features
from training.genuine_context_suffix import suffix_view,suffix_batch,half_short_requests
from training.register_written_attack import batch
class GenuineContextSuffixTests(unittest.TestCase):
 def setUp(self):
  tokens=[dict(role='note',pitch=60,written_duration_quarters='1/2'),dict(role='rest',pitch=None,written_duration_quarters='1/2'),dict(role='note',pitch=64,written_duration_quarters='1/2'),dict(role='grace',pitch=65,written_duration_quarters='1/4'),dict(role='note',pitch=67,written_duration_quarters='1/2')]
  self.row=dict(observed=tokens,target=dict(role='note',pitch=69,written_duration_quarters='1/2'),target_intervening_timing=[])
  self.view=[a+[.1*i,.2,.3,.4,.5,0. if t['pitch'] is None else t['pitch']/127.] for i,(a,t) in enumerate(zip(adjacent_features(tokens),tokens))]
 def test_removed_pitch_cannot_leak_through_first_interval(self):
  v=suffix_view(self.row,self.view,3);self.assertEqual(v[0][0],255);self.assertEqual(v[1][0],128);self.assertEqual(v[2][0],129)
  for a,b in zip(v,self.view[-3:]):self.assertEqual(a[1:],b[1:])
 def test_first_attack_after_silence_has_unknown_predecessor(self):
  v=suffix_view(self.row,self.view,4);self.assertEqual(v[0][1],2);self.assertEqual(v[1][0],255)
 def test_full_request_and_source_data_unchanged(self):
  before=copy.deepcopy((self.row,self.view));self.assertEqual(suffix_view(self.row,self.view,64),self.view);suffix_view(self.row,self.view,1);self.assertEqual(before,(self.row,self.view))
 def test_one_actual_attack_and_known_clock_preserved(self):
  v=suffix_view(self.row,self.view,1);self.assertEqual(len(v),1);self.assertEqual(v[0][0],255);self.assertEqual(v[0][3:],self.view[-1][3:])
 def test_targets_and_anchors_identical_with_duplicate_source_occurrences(self):
  dv={'1/2':1};wv={'0':1};full=batch([self.row],[0,0],[self.view],dv,wv);short=suffix_batch([self.row],[0,0],[self.view],[1,3],dv,wv)
  self.assertEqual(short[1].tolist(),[1,3]);self.assertTrue(torch.equal(full[2],short[2]));self.assertTrue(torch.equal(full[3],short[3]));self.assertEqual(short[0][0,0,0],255)
 def test_half_batch_retains_same_cohort_slots(self):
  r=half_short_requests(([1,2,4,8,16,32]*11)[:64]);self.assertEqual(len(r),128)
  for a,b in [(0,32),(32,64),(64,96),(96,112),(112,128)]:self.assertEqual(r[a:b].count(64),(b-a)//2)
 def test_invalid_requests(self):
  for n in (0,-1,65):
   with self.assertRaises(ValueError):suffix_view(self.row,self.view,n)
  with self.assertRaises(ValueError):half_short_requests([1]*63)
