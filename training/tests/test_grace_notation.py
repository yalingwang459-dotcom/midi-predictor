import unittest
from training.grace_notation import encode_written_events,next_attack_rows

def e(t,p,d=1,g=0):return dict(kind='note' if p is not None else 'rest',is_grace=g!=0,onset_quarters=str(t),grace_offset_quarters=str(g),duration_quarters=str(d),pitch_midi=p)
class GraceCodec(unittest.TestCase):
 def test_main_clock_not_advanced_by_grace(self):
  tokens,trace=encode_written_events([e(0,60),e(1,62,'1/8','-1/4'),e(1,64,'1/8','-1/8'),e(1,65)])
  self.assertEqual([t['role'] for t in tokens],['note','grace','grace','note']);self.assertEqual(len(trace),4)
 def test_future_grace_duration_offset_not_input(self):
  a=[e(0,60),e(1,62,'1/8','-1/4'),e(1,64,'1/8','-1/8'),e(1,65)]
  b=[e(0,60),e(1,62,'1/8','-5/8'),e(1,70,'1/2','-1/2'),e(1,65)]
  ra,_,_=next_attack_rows(a,'w','l');rb,_,_=next_attack_rows(b,'w','l')
  self.assertEqual(ra[1]['observed'],rb[1]['observed']);self.assertNotEqual(ra[1]['target'],rb[1]['target'])
  self.assertNotIn('grace_offset_quarters',str(ra))
 def test_rests_are_targets_until_observed(self):
  rows,_,_=next_attack_rows([e(0,60),e(1,None),e(2,62)],'w','l')
  self.assertEqual(len(rows),1);self.assertEqual(len(rows[0]['observed']),1);self.assertEqual(rows[0]['target_intervening_rests'][0]['role'],'rest')
 def test_reject_chords_overlap_gaps_and_ties(self):
  for events in ([e(0,60),e(0,64)],[e(0,60),e('1/2',64)],[e(0,60),e(2,64)],[e(0,60),dict(kind='tie')]):
   with self.assertRaises(ValueError):encode_written_events(events)
 def test_every_target_is_one_attack(self):
  rows,tokens,trace=next_attack_rows([e(0,60),e(1,62,'1/3','-1/3'),e(1,64)],'w','l')
  self.assertEqual(len(rows),2);self.assertTrue(all(r['target']['role'] in ('note','grace') for r in rows))
if __name__=='__main__':unittest.main()
