import unittest,runpy,copy
from pathlib import Path
f=runpy.run_path(str(Path(__file__).resolve().parents[2]/'scripts/audit-studio-timing-feedback-v260.py'))['histories']
class TimingReplayTest(unittest.TestCase):
 def sample(self):
  return [dict(pitch=77,start_beat=0.,duration_beats=.5,velocity=80)],[dict(pitch=77,start_beat=.25,duration_beats=.5,velocity=80),dict(pitch=79,start_beat=.5,duration_beats=.25,velocity=80)],[dict(wait_head_gap=.25),dict(wait_head_gap=0.)]
 def test_unobserved_future_cannot_change_current_history(self):
  p,e,r=self.sample();a=f(p,e,r,1,'gap_replay');e[1].update(pitch=1,start_beat=999,duration_beats=99);r[1]['wait_head_gap']=999;self.assertEqual(a,f(p,e,r,1,'gap_replay'))
 def test_zero_step_uses_only_supplied_prefix(self):
  p,e,r=self.sample()
  for arm in ('native','gap_replay','grid_four_four'):
   self.assertEqual(f(p,e,r,0,arm),(p,[4,4]))
 def test_interventions_preserve_pitch_and_do_not_mutate_source_trace(self):
  p,e,r=self.sample();before=copy.deepcopy((p,e,r))
  for arm in ('native','gap_replay','grid_four_four','native_six_eight','grid_six_eight'):
   notes,meter=f(p,e,r,2,arm);self.assertEqual([x['pitch'] for x in notes],[77,77,79]);self.assertEqual(notes[0],p[0])
  self.assertEqual((p,e,r),before)
 def test_gap_clock_uses_previous_known_duration_without_new_pitch(self):
  p,e,r=self.sample();notes,_=f(p,e,r,2,'gap_replay')
  for a,b in zip(notes,notes[1:]):self.assertGreaterEqual(b['start_beat'],a['start_beat']+a['duration_beats'])
 def test_meter_intervention_alone_does_not_rewrite_events(self):
  p,e,r=self.sample();a,ma=f(p,e,r,2,'native');b,mb=f(p,e,r,2,'native_six_eight');self.assertEqual(a,b);self.assertEqual(ma,[4,4]);self.assertEqual(mb,[6,8])
