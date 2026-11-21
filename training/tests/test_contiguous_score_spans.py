import unittest
from music21 import stream,note,chord,meter,tie,bar
from training.contiguous_score_spans import supported_spans
class SpanTests(unittest.TestCase):
 def part(self):
  p=stream.Part();m=stream.Measure(number=1);m.insert(0,meter.TimeSignature('4/4'));p.append(m);return p,m
 def test_grace_is_boundary_not_deleted_successor(self):
  p,m=self.part();m.append(note.Note(60,quarterLength=1));m.append(note.Note(61,quarterLength=1));m.append(note.Note(65).getGrace());m.append(note.Note(62,quarterLength=1));m.append(note.Note(63,quarterLength=1));r=supported_spans(p,2);self.assertEqual([[e['pitch'] for e in s] for s in r['spans']],[[60,61],[62,63]]);self.assertEqual([e['source_attack_index'] for e in r['spans'][1]],[3,4])
 def test_chord_and_tie_boundaries_never_stitch(self):
  p,m=self.part();m.append(note.Note(60,quarterLength=1));m.append(chord.Chord([62,65],quarterLength=1));n=note.Note(66,quarterLength=1);n.tie=tie.Tie('start');m.append(n);m.append(note.Note(67,quarterLength=1));r=supported_spans(p,2);self.assertFalse(r['spans']);self.assertEqual(len(r['raw_events']),4)
 def test_repeat_boundary_preserves_both_source_sides(self):
  p,m=self.part();m.append(note.Note(60,quarterLength=2));m.append(note.Note(62,quarterLength=2));m.rightBarline=bar.Repeat(direction='end');n=stream.Measure(number=2);n.append(note.Note(64,quarterLength=2));n.append(note.Note(65,quarterLength=2));p.append(n);r=supported_spans(p,2);self.assertEqual([[e['pitch'] for e in s] for s in r['spans']],[[60,62],[64,65]])
 def test_overlap_component_excluded_whole(self):
  p,m=self.part();m.insert(0,note.Note(60,quarterLength=2));m.insert(1,note.Note(62,quarterLength=2));r=supported_spans(p,2);self.assertFalse(r['spans']);self.assertTrue(all(e['kind']=='overlap' for e in r['raw_events']))
 def test_meter_change_splits_without_losing_following_source(self):
  p,m=self.part()
  for pitch in [60,61,62,63]:m.append(note.Note(pitch,quarterLength=1))
  b=stream.Measure(number=2);b.insert(0,meter.TimeSignature('3/4'))
  for pitch in [64,65,66]:b.append(note.Note(pitch,quarterLength=1))
  p.append(b);r=supported_spans(p,2);self.assertEqual([len(x) for x in r['spans']],[4,3]);self.assertEqual([x[0]['meter'] for x in r['spans']],[(4,4),(3,4)])
if __name__=='__main__':unittest.main()
