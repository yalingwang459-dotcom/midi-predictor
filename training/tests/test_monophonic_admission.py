import unittest
from training.monophonic_admission import check_line,next_event_rows

def n(t,p,d='1'):return dict(kind='note',is_grace=False,onset_quarters=str(t),duration_quarters=str(d),pitch_midi=p)
class Admission(unittest.TestCase):
 def test_source_targets_and_context(self):
  events=[n(i,60+i%4) for i in range(68)];rows=next_event_rows(events,'work','line')
  self.assertEqual(len(rows),67);self.assertEqual(rows[-1]['observed'],events[3:67]);self.assertEqual(rows[-1]['target'],events[67])
  for row in rows:self.assertTrue(all(e['onset_quarters']!=row['target']['onset_quarters'] for e in row['observed']))
 def test_entire_line_rejected_not_repaired(self):
  for events in ([n(0,60),n(0,64)],[n(0,60,2),n(1,62)],[dict(n(0,60),is_grace=True),n(1,62)],[n(0,60),dict(kind='tie',onset_quarters='0')]):
   self.assertFalse(check_line(events)['structurally_eligible'])
   with self.assertRaises(ValueError):next_event_rows(events,'w','l')
 def test_no_rounding_or_gap_clipping(self):
  self.assertFalse(check_line([n('1/7',60)])['structurally_eligible'])
  with self.assertRaises(ValueError):next_event_rows([n(0,60),n(4,62)],'w','l')
 def test_future_changes_do_not_change_earlier_observed_inputs(self):
  a=[n(i,60+i) for i in range(5)];b=a[:3]+[n(3,78),n(4,80)]
  x=next_event_rows(a,'w','l');y=next_event_rows(b,'w','l')
  self.assertEqual(x[2]['observed'],y[2]['observed']);self.assertNotEqual(x[2]['target'],y[2]['target'])
if __name__=='__main__':unittest.main()
