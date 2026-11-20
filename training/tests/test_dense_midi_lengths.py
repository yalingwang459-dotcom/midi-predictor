import unittest,torch
from training.dense_midi_lengths import dense_lengths,SPARSE,MISSING
class DenseLengthTests(unittest.TestCase):
 def test_preserves_short_and_half_slots_and_capped_short_inputs(self):
  requested=list(SPARSE)*20;actual=dense_lengths(requested,torch.Generator().manual_seed(210));self.assertEqual(len(actual),len(requested));self.assertEqual(set(MISSING),set(range(5,33))-set(SPARSE))
  for i,(a,b) in enumerate(zip(requested,actual)):
   if a<=4 or i%2:self.assertEqual(a,b)
   else:self.assertIn(b,MISSING)
   for available in (1,2,3,4):self.assertEqual(min(a,available),min(b,available))
 def test_reproducible_complete_support_and_invalid_input(self):
  a=dense_lengths([32]*1000,torch.Generator().manual_seed(211));b=dense_lengths([32]*1000,torch.Generator().manual_seed(211));self.assertEqual(a,b);self.assertEqual({v for i,v in enumerate(a) if i%2==0},set(MISSING))
  with self.assertRaises(ValueError):dense_lengths([0],torch.Generator())
if __name__=='__main__':unittest.main()
