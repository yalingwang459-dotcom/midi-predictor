import unittest,torch
from training.note_repetition import consecutive_note_run,checked_run,connected_pitches
from training.stable_note_sampling import recover_pitch
from training.note_loop_guard import apply_loop_guard
from training.next_note import repetition_adjustment
from training.melody_policy import horizontal_stats

class TimedRepetitionTests(unittest.TestCase):
 def notes(self,onsets=(0,12,24,36),duration=12):return [(s,0,77,duration,80) for s in onsets]
 def test_gap_and_overlap_reset_not_round_away_a_tick(self):
  self.assertEqual(consecutive_note_run(self.notes()),4)
  self.assertEqual(consecutive_note_run(self.notes((0,13,26,39))),1)
  self.assertEqual(consecutive_note_run(self.notes((0,11,22,33))),1)
  self.assertEqual(consecutive_note_run(self.notes((0,12,25,37))),2)
 def test_long_note_and_different_pitch_or_track_do_not_merge(self):
  self.assertEqual(consecutive_note_run([(0,0,77,240,80)]),1)
  ns=self.notes();ns[-2]=(24,0,79,12,80);self.assertEqual(consecutive_note_run(ns),1)
  ns=self.notes();ns[-1]=(36,1,77,12,80);self.assertEqual(consecutive_note_run(ns),1)
 def test_recovery_does_not_trigger_over_rests(self):
  z=torch.zeros(128);z[77]=2;ns=self.notes((0,24,48,72));pitch,p=recover_pitch(z,ns,[[14,n[0]%96] for n in ns]);self.assertEqual(pitch,77);self.assertFalse(p['recovery_triggered']);self.assertEqual(p['observed_run_length'],1)
 def test_future_predicted_rest_does_not_trigger_any_control(self):
  ns=self.notes();pitches=[77]*4;z=torch.zeros(128);z[77]=2
  self.assertEqual(repetition_adjustment(pitches,True,notes=ns,next_start=49)[2],0)
  a,p=apply_loop_guard(z,pitches,notes=ns,next_start=49);self.assertFalse(p['triggered']);self.assertEqual(int(a.argmax()),77)
  _,p=recover_pitch(z,ns,[[14,n[0]%96] for n in ns],next_start=49);self.assertFalse(p['recovery_triggered'])
 def test_timed_statistics_and_alignment(self):
  ns=self.notes((0,24,48,72));stats=horizontal_stats([77]*4,events=ns);self.assertEqual(stats['longest_same_pitch_run'],1);self.assertEqual(stats['transitions'],0);self.assertIsNone(stats['same_pitch_rate']);self.assertEqual(connected_pitches(ns),[77])
  with self.assertRaises(ValueError):checked_run([60]*4,ns)
 def test_real_backend_reports_gapped_notes_correctly(self):
  from training.tests.test_interval_note_backend import IntervalBackendTests
  fixture=IntervalBackendTests();value=fixture.value((77,77,77,77))
  for i,n in enumerate(value['project']['tracks'][0]['notes']):n['start_beat']=i
  from training.interval_note_backend import IntervalNoteEngine
  result=IntervalNoteEngine().generate(value);proof=result['explanation'];self.assertEqual(proof['loop_guard']['observed_run_length'],1);self.assertLessEqual(proof['loop_guard']['run_length'],1);self.assertFalse(proof['loop_guard']['triggered']);self.assertEqual(proof['melody_policy']['stats']['longest_same_pitch_run'],1)
