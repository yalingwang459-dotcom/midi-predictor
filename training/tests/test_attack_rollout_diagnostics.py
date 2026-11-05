import unittest
from training.attack_rollout_diagnostics import diagnose

def events(pitches):return [dict(pitch=p,role='note',written_duration_quarters=str(i%2+1),wait_quarters='0') for i,p in enumerate(pitches)]
class Diagnostics(unittest.TestCase):
 def test_same_note_and_pitch_cycle(self):
  r=diagnose(events([60]*24));self.assertEqual(r['longest_same_pitch_run'],24)
  r=diagnose(events([60,62]*8));self.assertEqual(r['pitch_cycles'][0]['maximum_full_repetitions'],8);self.assertEqual(r['longest_same_pitch_run'],1)
 def test_signed_steps_and_bounds(self):
  r=diagnose(events([0,1,3,4,6,5,3,127]));self.assertEqual(r['longest_stepwise_same_direction_notes'],5);self.assertEqual(r['physical_midi_bound_attacks'],2)
 def test_empty(self):self.assertEqual(diagnose([])['longest_same_pitch_run'],0)
if __name__=='__main__':unittest.main()
