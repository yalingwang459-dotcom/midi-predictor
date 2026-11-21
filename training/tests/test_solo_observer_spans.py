import unittest
from training.solo_observer_spans import solo_spans
class SoloSpanTests(unittest.TestCase):
 def event(self,p,t,grace=False,kind='note'):return dict(kind=kind,pitch_midi=p,onset_quarters=str(t),duration_quarters='1' if kind=='note' else '0',is_grace=grace,grace_offset_quarters='-1/8' if grace else '0',bar_position_quarters=str(t%4),meter=[4,4])
 def test_grace_breaks_both_sides_without_fabricated_target(self):
  events=[self.event(60,0),self.event(61,1),self.event(65,2,True),self.event(62,2),self.event(63,3)];r=solo_spans(events,2);self.assertEqual([[e['pitch'] for e in s] for s in r['spans']],[[60,61],[62,63]]);self.assertEqual([e['source_attack_index'] for e in r['spans'][1]],[3,4])
 def test_articulation_not_attack_and_tie_is_boundary(self):
  r=solo_spans([self.event(60,0),self.event(None,0,kind='articulation'),self.event(62,1)],2);self.assertEqual(len(r['spans']),1);r=solo_spans([self.event(60,0),self.event(None,1,kind='tie'),self.event(62,1)],2);self.assertFalse(r['spans'])
 def test_wrong_meter_phase_does_not_join(self):
  a=self.event(60,0);b=self.event(62,1);b['bar_position_quarters']='2';self.assertFalse(solo_spans([a,b],2)['spans'])
if __name__=='__main__':unittest.main()
