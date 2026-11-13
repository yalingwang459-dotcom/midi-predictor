import copy,unittest
from training.anchored_grace_notation import encode_anchored_written_events as encode

def note(t,p=60,d='1',g='0'):
 return dict(kind='note',onset_quarters=str(t),pitch_midi=p,duration_quarters=str(d),grace_offset_quarters=str(g),is_grace=g!='0')
class AnchoredGraceTests(unittest.TestCase):
 def test_after_grace_keeps_main_duration_and_original_anchor(self):
  events=[note(0,d='2'),note('3/2',62,'1/4','-1/2'),note('3/2',64,'1/4','-1/4'),note(2,65)]
  before=copy.deepcopy(events);out=encode(events)
  self.assertEqual(out['main_end_quarters'],'3');self.assertEqual(out['trace'],before);self.assertEqual(events,before)
  self.assertEqual([t['role'] for t in out['tokens']],['written_note','grace','grace','written_note'])
 def test_future_mutation_and_removal_do_not_change_visible_tokens(self):
  a=[note(0,d='2'),note('3/2',62,'1/4','-1/2'),note('3/2',64,'1/4','-1/4'),note(2,65)]
  b=copy.deepcopy(a);b[2]=note('3/2',71,'1/2','-1/8');b[3]=note(2,70,'2')
  self.assertEqual(encode(a)['tokens'][:2],encode(b)['tokens'][:2]);self.assertEqual(encode(a[:2])['tokens'],encode(a)['tokens'][:2])
  self.assertNotIn('grace_offset',str(encode(a)['tokens']))
 def test_ties_remain_written_heads_not_future_merged_durations(self):
  a=[note(0),dict(kind='tie'),note(1),note(2,62)];out=encode(a)
  self.assertEqual(len(out['tokens']),3);self.assertEqual(out['raw_events'],a);self.assertFalse(out['training_ready'])
 def test_reject_chords_gaps_overlaps_or_unanchored_graces(self):
  for events in ([note(0),note(0,64)],[note(0),note(2)],[note(0,d='2'),note(1)],[note(0),note(2,62,'1/4','-1/4')]):
   with self.assertRaises(ValueError):encode(events)
