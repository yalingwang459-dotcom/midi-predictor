import unittest
from training.transition_replay import transition_pools,replay_batch,REPLACEMENT_SLOTS
from training.genuine_context_suffix import half_short_requests
class TransitionReplayTests(unittest.TestCase):
 def row(self,d='1/2',w='0',last='1/2'):
  return dict(observed=[dict(pitch=60,written_duration_quarters=last)],target=dict(pitch=60,written_duration_quarters=d),target_intervening_timing=[] if w=='0' else [dict(written_duration_quarters=w)])
 def test_pools_use_actual_duration_and_summed_intervening_silence(self):
  rows=[self.row(),self.row(w='1/4'),self.row(d='1'),self.row(d='1',w='1/2')];self.assertEqual(transition_pools(rows,[0,1,2,3]),([1,3],[2,3]))
 def test_unselected_targets_never_enter_pools(self):
  rows=[self.row(),self.row(w='1/4'),self.row(d='1'),self.row(d='2',w='4')];self.assertEqual(transition_pools(rows,[0,1,2]),([1],[2]))
 def test_retains96_slots_and_all_repeat_purcell_slots_without_mutation(self):
  original=list(range(128));before=original.copy();out=replay_batch(original,list(range(200,216)),list(range(300,316)));self.assertEqual(original,before);self.assertEqual(out[96:],before[96:]);self.assertEqual(sum(a==b for a,b in zip(out,before)),96)
 def test_each_rare_pool_gets_eight_full_and_eight_short_inputs(self):
  requests=half_short_requests([1]*64)
  for parity in [0,1]:self.assertEqual(sum(requests[i]==64 for i in REPLACEMENT_SLOTS[parity::2]),8);self.assertEqual(len(REPLACEMENT_SLOTS[parity::2]),16)
 def test_no_forced_pitch_changes_or_rejection_of_legitimate_repeat_labels(self):
  rows=[self.row(w='1/4'),self.row(d='1')];before=repr(rows);transition_pools(rows,[0,1]);self.assertEqual(repr(rows),before);self.assertEqual(rows[0]['target']['pitch'],60)
 def test_invalid_requests(self):
  for ids in [[],[0,0],[9]]:
   with self.assertRaises(ValueError):transition_pools([self.row() ],ids)
  with self.assertRaises(ValueError):transition_pools([self.row()],[0])
  with self.assertRaises(ValueError):replay_batch([0]*128,[0]*15,[0]*16)
