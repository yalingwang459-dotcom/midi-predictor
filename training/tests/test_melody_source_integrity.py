"""Source event integrity for the data audit, without inferred composition rules."""
import unittest
from music21 import stream,note,meter,tie
from training.cross_style_data import score_material,make_rows
from training.single_note_training import monophonic_segments,samples
from training.interval_note_model import unpack

class MelodySourceIntegrityTests(unittest.TestCase):
 def score(self,tied):
  score=stream.Score();part=stream.Part();bar=stream.Measure(number=1);bar.timeSignature=meter.TimeSignature('4/4')
  for i in range(2):
   n=note.Note('C4',quarterLength=1)
   if tied:n.tie=tie.Tie('start' if i==0 else 'stop')
   bar.append(n)
  bar.append(note.Note('D4',quarterLength=1));bar.append(note.Rest(quarterLength=1));part.append(bar);score.append(part);return score
 def test_tied_segments_become_one_held_note(self):
  notes,_,_=score_material(self.score(True));self.assertEqual([n['pitch'] for n in notes],[60,62]);self.assertEqual(notes[0]['duration_beats'],2)
 def test_separate_same_pitch_attacks_stay_separate(self):
  notes,_,_=score_material(self.score(False));self.assertEqual([n['pitch'] for n in notes],[60,60,62]);self.assertEqual([n['duration_beats'] for n in notes],[1,1,1])
 def test_long_rest_is_a_reset_not_a_phrase_annotation(self):
  notes=[dict(pitch=60,start_beat=t,duration_beats=1,velocity=80) for t in (0,1,5,6)]
  segments=list(monophonic_segments(notes));self.assertEqual([len(s) for s in segments],[2,2])
  rows,_=make_rows(notes,lambda t:[14,round(t*24)%96],[],'fixture',maximum=None)
  self.assertEqual(len(rows),2);self.assertTrue(all(r['context_notes']==1 for r in rows));self.assertTrue(all('phrase_end' not in r for r in rows))

 def test_subgrid_attacks_cannot_become_overlapping_training_events(self):
  notes=[dict(pitch=60+i,start_beat=t,duration_beats=1/36 if i<3 else 1,velocity=80) for i,t in enumerate((0,1/36,2/36,1))]
  original=list(samples(notes,'fixture',context_notes=64,reject_quantized_overlap=False));clean=list(samples(notes,'fixture',context_notes=64))
  self.assertGreater(len(original),len(clean))
  for row in clean:
   ns,target=unpack(row);ns.append(target);self.assertTrue(all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:])))
 def test_irregular_unpadded_bar_has_no_claimed_metric_phase(self):
  score=self.score(False);part=score.parts[0];short=stream.Measure(number=2);short.append(note.Note('E4',quarterLength=2.5));part.append(short);full=stream.Measure(number=3);full.append(note.Note('F4',quarterLength=4));part.append(full)
  _,timing,bounds=score_material(score);self.assertIsNone(timing(4));self.assertIsNone(timing(6));self.assertEqual(timing(6.5),[14,0]);self.assertTrue({4,6.5}.issubset(bounds))
 def test_explicit_pickup_padding_preserves_phase(self):
  score=stream.Score();part=stream.Part();bar=stream.Measure(number=0);bar.timeSignature=meter.TimeSignature('4/4');bar.append(note.Note('C4',quarterLength=1));bar.paddingLeft=3;part.append(bar);score.append(part)
  _,timing,_=score_material(score);self.assertEqual(timing(0),[14,72])
