import copy,unittest
from training.causal_tie_attacks import causal_tie_attacks as encode

def n(t,p=60,d='1',g='0'):
 return dict(kind='note',onset_quarters=str(t),pitch_midi=p,duration_quarters=d,grace_offset_quarters=g,is_grace=g!='0',meter=[4,4])
def tie(t):return dict(kind='tie',onset_quarters=str(t),grace_offset_quarters='0')
class CausalTieAttacksTests(unittest.TestCase):
 def test_chain_and_legitimate_repeat_are_different(self):
  events=[n(0),tie(0),n(1),tie(1),n(2),n(3)];before=copy.deepcopy(events);out=encode(events)
  self.assertEqual(out['attack_indices'],[0,3]);self.assertEqual(out['continuation_indices'],[1,2]);self.assertEqual(out['raw_events'],before);self.assertEqual(events,before)
  self.assertTrue(all(t['written_duration_quarters']=='1' for t in out['tokens']))
 def test_visible_prefix_does_not_require_future_continuation(self):
  a=encode([n(0),tie(0)]);b=encode([n(0),tie(0),n(1,d='2')])
  self.assertEqual(a['tokens'],b['tokens'][:1]);self.assertTrue(a['pending_tie_at_prefix_end']);self.assertFalse(b['pending_tie_at_prefix_end'])
 def test_after_grace_stays_an_attack(self):
  out=encode([n(0,d='2'),n('3/2',62,'1/4','-1/4'),n(2,64)])
  self.assertEqual(out['attack_indices'],[0,1,2]);self.assertEqual(out['tokens'][1]['role'],'grace_attack')
 def test_broken_ties_rejected_without_repair(self):
  for events in ([n(0),tie(0),n(1,62)],[n(0),tie(0),n(1,60,'1/4','-1/4')],[n(0),tie(0),tie(0)],[n(0),tie(2)]):
   with self.assertRaises(ValueError):encode(events)
