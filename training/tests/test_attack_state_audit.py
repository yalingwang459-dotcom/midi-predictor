import copy,unittest
from training.attack_state_audit import input_fingerprint,finite_state_fingerprint
from training.past_duration_timeline import duration_batch

def history():return [dict(pitch=60,role='note_attack',onset_quarters='0',meter=[4,4],bar_position_quarters='0',known_duration_quarters='1'),dict(pitch=62,role='note_attack',onset_quarters='1',meter=[4,4],bar_position_quarters='1',known_duration_quarters='1')]
class AttackStateAuditTests(unittest.TestCase):
 def test_absolute_time_translation_preserves_state(self):
  a=history();b=copy.deepcopy(a)
  for e in b:e['onset_quarters']=str(int(e['onset_quarters'])+8)
  self.assertEqual(finite_state_fingerprint(a),finite_state_fingerprint(b));self.assertEqual(input_fingerprint(duration_batch([a])),input_fingerprint(duration_batch([b])))
 def test_masked_current_duration_can_hide_distinct_transition_state(self):
  a=history();b=copy.deepcopy(a);b[-1]['known_duration_quarters']='2'
  self.assertEqual(input_fingerprint(duration_batch([a])),input_fingerprint(duration_batch([b])));self.assertNotEqual(finite_state_fingerprint(a),finite_state_fingerprint(b))
 def test_pitch_and_phase_changes_are_not_equal(self):
  a=history();b=copy.deepcopy(a);b[-1]['pitch']=63
  self.assertNotEqual(input_fingerprint(duration_batch([a])),input_fingerprint(duration_batch([b])));b=copy.deepcopy(a);b[-1]['bar_position_quarters']='2'
  self.assertNotEqual(finite_state_fingerprint(a),finite_state_fingerprint(b))
 def test_history_before_window_is_explicitly_ignored(self):
  a=[copy.deepcopy(history()[i%2]) for i in range(66)]
  for i,e in enumerate(a):e['onset_quarters']=str(i);e['bar_position_quarters']=str(i%4)
  b=copy.deepcopy(a);b[0]['pitch']=80
  self.assertEqual(finite_state_fingerprint(a),finite_state_fingerprint(b))
