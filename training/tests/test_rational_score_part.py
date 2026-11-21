import unittest
from fractions import Fraction as Q
from music21 import stream,note,meter,tie,chord
from training.rational_score_part import read_part
class RationalPartTests(unittest.TestCase):
 def part(self):
  p=stream.Part();m=stream.Measure(number=1);m.insert(0,meter.TimeSignature('4/4'));p.append(m);return p,m
 def test_no_repeat_complete_order_exact_thirds_and_rest(self):
  p,m=self.part()
  for i in range(3):m.append(note.Note(60+i,quarterLength=Q(1,3)))
  m.append(note.Rest(quarterLength=1));m.append(note.Note(65,quarterLength=2));r=read_part(p);self.assertEqual(r['navigation_plan'],[0]);self.assertEqual([e['onset'] for e in r['events']],[Q(0),Q(1,3),Q(2,3),Q(2)]);self.assertEqual(r['events'][0]['duration'],Q(1,3))
 def test_merge_ties_without_pitch_replacement(self):
  p,m=self.part();a=note.Note(60,quarterLength=4);a.tie=tie.Tie('start');m.append(a);b=stream.Measure(number=2);n=note.Note(60,quarterLength=1);n.tie=tie.Tie('stop');b.append(n);b.append(note.Note(62,quarterLength=3));p.append(b);r=read_part(p);self.assertEqual(r['events'][0],dict(pitch=60,onset=Q(0),duration=Q(5)));self.assertEqual(r['events'][1]['onset'],Q(5))
 def test_chords_and_overlap_are_not_deleted(self):
  p,m=self.part();m.append(chord.Chord([60,64],quarterLength=4))
  with self.assertRaisesRegex(ValueError,'chords'):read_part(p)
  p,m=self.part();m.insert(0,note.Note(60,quarterLength=2));m.insert(1,note.Note(62,quarterLength=1))
  with self.assertRaisesRegex(ValueError,'Overlapping'):read_part(p)
if __name__=='__main__':unittest.main()
