import unittest
from training.causal_attack_examples import next_attack_examples as examples
from training.tests.test_causal_tie_attacks import n,tie

class CausalAttackExamplesTests(unittest.TestCase):
 def test_future_target_tie_duration_is_label_only(self):
  a=[n(0),n(1),tie(1),n(2),n(3,62)]
  b=[n(0),n(1),tie(1),n(2,d='2'),n(4,62)]
  x=examples(a,'w')['rows'][0];y=examples(b,'w')['rows'][0]
  self.assertEqual(x['observed'],y['observed']);self.assertEqual(x['target']['notated_total_tied_duration_quarters'],'2');self.assertEqual(y['target']['notated_total_tied_duration_quarters'],'3')
 def test_current_continuation_not_visible_and_not_silence(self):
  row=examples([n(0),tie(0),n(1),n(2,62)],'w')['rows'][0]
  self.assertEqual(len(row['observed']),1);self.assertEqual(row['observed'][0]['written_duration_quarters'],'1')
  self.assertEqual(row['target_timing'],dict(next_attack_onset_delta_quarters='2',intervening_notated_silence_quarters='0'))
 def test_grace_timing_is_unknown_not_zero(self):
  rows=examples([n(0,d='2'),n('3/2',62,'1/4','-1/4'),n(2,64)],'w')['rows']
  self.assertEqual(len(rows),2);self.assertTrue(all(r['target_timing'] is None for r in rows))
 def test_pending_target_tie_duration_censored(self):
  out=examples([n(0),n(1),tie(1)],'w')
  self.assertIsNone(out['rows'][0]['target']['notated_total_tied_duration_quarters']);self.assertTrue(out['final_attack_censored'])
