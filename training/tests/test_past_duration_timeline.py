import copy,unittest
import torch
from training.past_duration_timeline import duration_history,duration_batch,append_duration_generated
from training.tests.test_attack_timeline import clock
from training.tests.test_causal_tie_attacks import n,tie

class PastDurationTests(unittest.TestCase):
 def test_future_current_tie_length_is_hidden(self):
  a=duration_history(clock([n(0),tie(0)]));b=duration_history(clock([n(0),tie(0),n(1,d='2')]))
  for k,v in duration_batch([a]).items():
   if torch.is_tensor(v):self.assertTrue(torch.equal(v,duration_batch([b])[k]))
 def test_completed_past_tie_matches_flat_duration(self):
  a=duration_history(clock([n(0),tie(0),n(1),n(2,62)]));b=duration_history(clock([n(0,d='2'),n(2,62)]));self.assertEqual(a,b)
  self.assertEqual(duration_batch([a])['timing'][0,0,-1],1)
 def test_generated_current_becomes_known_only_when_past(self):
  h=duration_history(clock([n(0)]));out=append_duration_generated(h,dict(pitch=62,role='note_attack',onset_quarters='1',notated_duration_quarters='2'))
  self.assertEqual(duration_batch([out])['timing'][0,:,-1].tolist(),[1.,0.]);self.assertEqual(out[-1]['known_duration_quarters'],'2');self.assertEqual(len(h),1)
 def test_unknown_seed_duration_stays_unknown(self):
  h=duration_history(clock([n(0),tie(0)]));out=append_duration_generated(h,dict(pitch=62,role='note_attack',onset_quarters='2',notated_duration_quarters='1'))
  self.assertEqual(duration_batch([out])['timing'][0,:,-1].tolist(),[0.,0.]);self.assertIsNone(out[0]['known_duration_quarters'])
