import unittest
from training.next_note import prepare
class NextNoteTests(unittest.TestCase):
 def value(self):
  return dict(project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='m',instrument='piano',role='melody',notes=[dict(pitch=60,start_beat=0,duration_beats=.5,velocity=80)])]),selected_track_id='m')
 def test_no_bar_rounding(self):
  p,t,events,origin,q,start,limit=prepare(self.value())
  self.assertEqual(start,8)
  self.assertEqual(events[-1],['note',0,0,1,0,60,80,8])
 def test_empty_rejected(self):
  v=self.value();v['project']['tracks'][0]['notes']=[]
  with self.assertRaises(ValueError):prepare(v)
 def test_context_bounded(self):
  v=self.value();v['project']['tracks'][0]['notes']=[dict(pitch=60,start_beat=i/2,duration_beats=.5,velocity=80) for i in range(100)]
  self.assertEqual(len(prepare(v)[2]),67)
 def test_repeat_policy_is_optional_and_allows_first_repeat(self):
  from training.next_note import repetition_adjustment
  self.assertEqual(repetition_adjustment([67],True),(67,1,0.0))
  self.assertEqual(repetition_adjustment([67,67],True),(67,2,3.0))
  self.assertEqual(repetition_adjustment([67,67],False),(67,2,0.0))
  self.assertEqual(repetition_adjustment([67,67,69],True),(69,1,0.0))
  with self.assertRaises(ValueError):repetition_adjustment([67],'yes')
