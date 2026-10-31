import unittest
from training.listening_factorial import cross_notes
class FactorialTest(unittest.TestCase):
 def test_exact_separation_and_inputs_unchanged(self):
  pitch=[(0,0,60,24,80),(24,0,64,24,90)];rhythm=[(10,0,72,12,30),(34,0,74,48,40)];self.assertEqual(cross_notes(pitch,rhythm),[(10,0,60,12,76),(34,0,64,48,76)]);self.assertEqual(pitch[0],(0,0,60,24,80));self.assertEqual(rhythm[0],(10,0,72,12,30))
 def test_mismatched_lengths_rejected(self):
  with self.assertRaises(ValueError):cross_notes([(0,0,60,24,80)],[])
if __name__=='__main__':unittest.main()
