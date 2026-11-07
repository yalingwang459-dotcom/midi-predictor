import unittest
from training.fixed_update_batches import fixed_batches
class FixedBudget(unittest.TestCase):
 def test_complete_pass_then_partial_no_invention(self):
  batches=list(fixed_batches(list(range(10)),17,5,4));self.assertEqual(len(batches),5);self.assertEqual(sorted(sum([x for p,x in batches if p==0],[])),list(range(10)));self.assertEqual(sum(len(x) for p,x in batches if p==1),8)
 def test_reproducible_and_budget_equal_for_different_corpora(self):
  a=list(fixed_batches(list(range(7)),29,9,4));self.assertEqual(a,list(fixed_batches(list(range(7)),29,9,4)));self.assertEqual(len(a),len(list(fixed_batches(list(range(17)),29,9,4))))
 def test_no_repeated_index_in_one_pass(self):
  with self.assertRaises(ValueError):list(fixed_batches([1,1],0,1,2))
 def test_resume_prefix_does_not_depend_on_final_budget(self):
  ids=list(range(9));short=list(fixed_batches(ids,17,5,4));full=list(fixed_batches(ids,17,12,4));self.assertEqual(short,full[:5]);self.assertEqual(len(full[5:]),7)
if __name__=='__main__':unittest.main()
