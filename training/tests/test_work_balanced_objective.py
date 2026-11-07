import unittest
from training.work_balanced_objective import work_weights
class WorkBalance(unittest.TestCase):
 def test_equal_total_mass_per_work_and_unit_mean(self):
  ids=['a']*7+['b']*2+['c'];w=work_weights(ids);mass=[sum(w[x] for x in ids if x==work) for work in w];self.assertTrue(all(abs(x-len(ids)/3)<1e-12 for x in mass));self.assertAlmostEqual(sum(w[x] for x in ids)/len(ids),1)
 def test_order_invariant_and_equal_size_reduces_to_uniform(self):
  self.assertEqual(work_weights(['a','b','a','b']),{'a':1.,'b':1.});self.assertEqual(work_weights(['b','a','a']),work_weights(['a','b','a']))
 def test_empty_rejected(self):
  with self.assertRaises(ValueError):work_weights([])
if __name__=='__main__':unittest.main()
