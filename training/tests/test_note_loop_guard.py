import copy,unittest
import torch
from training.note_loop_guard import apply_loop_guard
from training.interval_note_backend import IntervalNoteEngine

class GuardTests(unittest.TestCase):
 def test_allows_first_four_and_preserves_raw_scores(self):
  z=torch.zeros(128);z[60]=100;before=z.clone()
  for n in (1,2,3):
   adjusted,proof=apply_loop_guard(z,[60]*n);self.assertEqual(int(adjusted.argmax()),60);self.assertFalse(proof['triggered'])
  adjusted,proof=apply_loop_guard(z,[60]*4);self.assertNotEqual(int(adjusted.argmax()),60);self.assertTrue(proof['changed_selection']);torch.testing.assert_close(z,before)
 def test_protection_can_be_disabled_and_resets_after_change(self):
  z=torch.zeros(128);z[60]=100
  self.assertEqual(int(apply_loop_guard(z,[60]*24,False)[0].argmax()),60)
  self.assertEqual(int(apply_loop_guard(z,[60]*24+[62])[0].argmax()),60)
 def test_no_escape_outside_allowed_range(self):
  z=torch.full((128,),float('-inf'));z[60]=1
  with self.assertRaisesRegex(ValueError,'没有其他合法音高'):apply_loop_guard(z,[60]*4)
  with self.assertRaises(ValueError):apply_loop_guard(torch.zeros(128),[60],'yes')
 def test_synthetic_collapsed_model_cannot_loop_24(self):
  z=torch.full((128,),-1000.);z[77]=1000;z[74]=-999
  pitches=[77]
  for _ in range(24):pitches.append(int(apply_loop_guard(z,pitches)[0].argmax()))
  from training.melody_policy import horizontal_stats
  self.assertLessEqual(horizontal_stats(pitches)['longest_same_pitch_run'],4)

class RealEngineGuardTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1);cls.engine=IntervalNoteEngine()
 def request(self,pitches):
  return dict(selected_track_id='m',project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='m',instrument='piano',role='melody',notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(pitches)])]))
 def test_real_weight_four_repeat_input_default_guard(self):
  v=self.request([77]*4);before=copy.deepcopy(v);r=self.engine.generate(v)
  self.assertTrue(r['explanation']['loop_guard']['triggered']);self.assertNotEqual(r['notes'][0]['pitch'],77);self.assertEqual(v,before)
  v['loop_guard']=False;raw=self.engine.generate(v)
  self.assertEqual(r['explanation']['pitch_candidates'],raw['explanation']['pitch_candidates'])
 def test_feedback_24_requests_bounded(self):
  v=self.request([77]*4)
  for _ in range(24):
   r=self.engine.generate(v);v['project']['tracks'][0]['notes'].append(r['notes'][0])
  from training.melody_policy import horizontal_stats
  self.assertLessEqual(horizontal_stats([n['pitch'] for n in v['project']['tracks'][0]['notes']])['longest_same_pitch_run'],4)
