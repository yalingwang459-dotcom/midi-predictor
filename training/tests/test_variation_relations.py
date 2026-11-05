import unittest
from training.variation_relations import note_runs,longest_witness

def note(t,p,d=1,grace=False):return dict(kind='note',onset_quarters=str(t),duration_quarters=str(d),pitch_midi=p,is_grace=grace)
class Relations(unittest.TestCase):
 def test_transposition_and_rhythm_distinguished(self):
  a=[[note(i,p) for i,p in enumerate([60,62,65,64])]]
  b=[[note(2*i,p) for i,p in enumerate([65,67,70,69])]]
  self.assertEqual(longest_witness(a,b,False)['matched_transitions'],3)
  self.assertEqual(longest_witness(a,b,False)['witness']['uniform_transposition'],5)
  self.assertEqual(longest_witness(a,b,True)['matched_transitions'],0)
 def test_chord_is_barrier(self):
  runs=note_runs([note(0,60),note(1,62),note(1,65),note(2,64)],0,3)
  self.assertEqual([len(r) for r in runs],[1,1])
 def test_grace_and_tie_are_barriers(self):
  events=[note(0,60),note(1,62,grace=True),note(1,64),note(2,65),dict(kind='tie',onset_quarters='2'),note(3,67)]
  self.assertEqual([len(r) for r in note_runs(events,0,4)],[1,1])
 def test_gap_preserved_and_boundary_not_trimmed(self):
  a=note_runs([note(0,60),note(2,62),note(3,64,2)],0,4)
  b=note_runs([note(0,65),note(1,67)],0,4)
  self.assertEqual(longest_witness(a,b,False)['matched_transitions'],1)
  self.assertEqual(longest_witness(a,b,True)['matched_transitions'],0)
if __name__=='__main__':unittest.main()
