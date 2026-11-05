import unittest,tempfile
from pathlib import Path
import mido
from training.score_reference import read_monophonic_midi,relative_segment
class ScoreReferenceTest(unittest.TestCase):
 def midi(self,messages):
  d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);p=Path(d.name)/'score.mid';m=mido.MidiFile(ticks_per_beat=480);track=mido.MidiTrack();m.tracks.append(track);track.extend(messages);m.save(p);return p
 def test_exact_rest_and_long_held_note_preserved(self):
  p=self.midi([mido.MetaMessage('time_signature',numerator=3,denominator=4),mido.Message('program_change',program=73),mido.Message('note_on',note=69,velocity=62),mido.Message('note_off',note=69,time=480),mido.Message('note_on',note=71,velocity=70,time=480),mido.Message('note_off',note=71,time=720)]);r=read_monophonic_midi(p);self.assertEqual([(n['onset_tick'],n['duration_tick']) for n in r['notes']],[(0,480),(960,720)]);self.assertEqual(r['programs'][0]['program'],73);self.assertEqual(r['ticks_per_quarter'],480)
 def test_polyphony_rejected_instead_of_extracting_a_voice(self):
  p=self.midi([mido.Message('note_on',note=60,velocity=80),mido.Message('note_on',note=64,velocity=80,time=240),mido.Message('note_off',note=60,time=240),mido.Message('note_off',note=64,time=240)])
  with self.assertRaises(ValueError):read_monophonic_midi(p)
 def test_missing_note_off_rejected(self):
  p=self.midi([mido.Message('note_on',note=60,velocity=80)])
  with self.assertRaises(ValueError):read_monophonic_midi(p)
 def test_excerpt_cannot_cut_tied_sustain(self):
  notes=[dict(onset_tick=0,duration_tick=720,pitch=69,velocity=62)]
  with self.assertRaises(ValueError):relative_segment(notes,0,480)
  self.assertEqual(relative_segment(notes,0,720),[(0,69,720,62)])
 def test_different_channels_not_silently_joined(self):
  p=self.midi([mido.Message('note_on',channel=0,note=60,velocity=80),mido.Message('note_off',channel=0,note=60,time=480),mido.Message('note_on',channel=1,note=62,velocity=80),mido.Message('note_off',channel=1,note=62,time=480)])
  with self.assertRaises(ValueError):read_monophonic_midi(p)
if __name__=='__main__':unittest.main()
