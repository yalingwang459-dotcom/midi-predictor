import unittest
from training.gap_only_clock import decode_gap_candidate

class GapClockTest(unittest.TestCase):
 def setUp(self):
  self.event=dict(pitch=60,role='note_attack',onset_quarters='2',visible_local_duration_quarters='3/2',visible_outgoing_tie=False)
  self.v=dict(durations=['1/4','2'],waits=['0','1/2'],deltas=['1/8'])
 def test_uses_current_duration_not_next_duration_or_fifth_head(self):
  a=decode_gap_candidate([129,0,0,1,0],self.event,self.v)
  b=decode_gap_candidate([129,0,1,1,999],self.event,self.v)
  self.assertEqual(a['onset_quarters'],'4');self.assertEqual(b['onset_quarters'],'4')
  self.assertNotEqual(a['notated_duration_quarters'],b['notated_duration_quarters'])
 def test_zero_wait_is_current_end(self):
  self.assertEqual(decode_gap_candidate([127,0,0,0,0],self.event,self.v)['onset_quarters'],'7/2')
 def test_rejects_unknown_tie_and_invalid_pitch(self):
  self.event['visible_outgoing_tie']=True
  with self.assertRaises(ValueError):decode_gap_candidate([127,0,0,0,0],self.event,self.v)
  self.event['visible_outgoing_tie']=False
  with self.assertRaises(ValueError):decode_gap_candidate([254,0,0,0,0],self.event,self.v)
