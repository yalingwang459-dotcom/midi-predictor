import unittest
from training.dense_source_suffix import DENSE_LENGTHS,DENSE_SLOTS,dense_requests
from training.genuine_context_suffix import half_short_requests
class DenseSuffixTests(unittest.TestCase):
 def test_only_eight_full_slots_change(self):
  base=half_short_requests(([1,2,4,8,16,32]*11)[:64]);before=list(base);new=dense_requests(base,list(DENSE_LENGTHS[:8]));self.assertEqual(base,before);self.assertEqual([i for i,(a,b) in enumerate(zip(base,new)) if a!=b],list(DENSE_SLOTS));self.assertEqual(sum(n==64 for n in new),56)
 def test_complete_missing_length_set(self):
  self.assertEqual(set(DENSE_LENGTHS)|{1,2,4,8,16,32},set(range(1,64)));self.assertEqual(len(DENSE_LENGTHS),57)
 def test_invalid_request_or_overwrite_rejected(self):
  base=[64]*128
  for extra in [[3]*7,[32]*8,[False]*8,[65]*8]:
   with self.assertRaises(ValueError):dense_requests(base,extra)
  base[0]=1
  with self.assertRaises(ValueError):dense_requests(base,[3]*8)
