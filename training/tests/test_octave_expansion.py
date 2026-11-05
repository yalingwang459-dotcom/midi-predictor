import unittest
from training.octave_expansion import expansion_witness

def n(t,p,d):return dict(kind='note',is_grace=False,onset_quarters=str(t),duration_quarters=str(d),pitch_midi=p)
class OctaveExpansion(unittest.TestCase):
 def test_octaves_and_subdivision(self):
  w=expansion_witness(n(0,40,1),[n(0,40,'1/2'),n('1/2',64,'1/2')])
  self.assertEqual(w['octave_offsets'],[0,2]);self.assertEqual(w['duration_fractions'],['1/2','1/2'])
 def test_no_partial_or_overlapping_cover(self):
  for events in ([n(0,60,'1/4')],[n(0,60,1),n(0,72,1)],[n(0,60,2)],[n('-1/2',60,1)]):
   self.assertIsNone(expansion_witness(n(0,60,1),events))
 def test_no_non_octave_match(self):
  self.assertIsNone(expansion_witness(n(0,60,1),[n(0,61,1)]))
 def test_no_grace_tie_or_rest_reduction(self):
  for extra in (dict(kind='tie',onset_quarters='0'),dict(n(0,60,'1/4'),is_grace=True),dict(n(0,60,1),kind='rest',pitch_midi=None)):
   self.assertIsNone(expansion_witness(n(0,60,1),[n(0,60,1),extra]))
 def test_exact_fractional_timing(self):
  w=expansion_witness(n('1/3',60,'2/3'),[n('1/3',72,'1/3'),n('2/3',60,'1/3')])
  self.assertEqual(w['span_end_quarters'],'1')
if __name__=='__main__':unittest.main()
