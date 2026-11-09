import unittest,copy
from training.tied_notation import resolve_ties

def note(p,t,d='1',kind='note'):
 return dict(kind=kind,pitch_midi=p,onset_quarters=str(t),duration_quarters=d,grace_offset_quarters='0',is_grace=False,meter=[4,4])
def tie(t):return note(None,t,'0','tie')
class TieTests(unittest.TestCase):
 def test_chain_is_one_attack_with_exact_rational_duration(self):
  events=[note(60,0,'1/3'),tie(0),note(60,'1/3','2/3'),tie('1/3'),note(60,1,'1/2'),note(62,'3/2')];before=copy.deepcopy(events);out,chains=resolve_ties(events);self.assertEqual([e['pitch_midi'] for e in out],[60,62]);self.assertEqual(out[0]['duration_quarters'],'3/2');self.assertEqual(len(chains[0]['source_event_indices']),3);self.assertEqual(events,before)
 def test_repeats_without_ties_stay_separate(self):
  out,chains=resolve_ties([note(60,0),note(60,1)]);self.assertEqual(len(out),2);self.assertEqual(chains,[])
 def test_ambiguous_or_broken_ties_are_not_repaired(self):
  for events in [[note(60,0),tie(0),note(62,1)],[note(60,0),tie(0),note(60,2)],[note(60,0),tie(0)],[note(60,0),note(64,0)],[tie(0),note(60,1)]]:
   with self.assertRaises(ValueError):resolve_ties(events)
if __name__=='__main__':unittest.main()
