import unittest
from collections import Counter
from training.work_balanced_batches import work_balanced_batches
class WorkBalancedBatchTests(unittest.TestCase):
 def setUp(self):self.rows=[dict(canonical_work='long') for _ in range(9)]+[dict(canonical_work='short') for _ in range(3)]+[dict(canonical_work='tiny')]
 def test_unequal_works_get_equal_slots_and_keep_exact_size(self):
  batches=list(work_balanced_batches(self.rows,list(range(13)),17,9,4));self.assertEqual([i for i,_ in batches],list(range(9)));self.assertTrue(all(len(ids)==4 for _,ids in batches));counts=Counter(self.rows[i]['canonical_work'] for _,ids in batches for i in ids);self.assertEqual(set(counts.values()),{12})
 def test_full_source_passes_carry_tails_within_each_work(self):
  ids=[i for _,b in work_balanced_batches(self.rows,list(range(13)),17,27,4) for i in b]
  for name,size in [('long',9),('short',3),('tiny',1)]:
   selected=[i for i in ids if self.rows[i]['canonical_work']==name]
   for start in range(0,len(selected)-size+1,size):self.assertEqual(len(set(selected[start:start+size])),size)
 def test_seed_reproducibility_and_unbalanced_prefix_difference_at_most_one(self):
  def run(seed):return list(work_balanced_batches(self.rows,list(range(13)),seed,8,5))
  self.assertEqual(run(17),run(17));self.assertNotEqual(run(17),run(29));counts=Counter()
  for _,batch in run(17):
   for i in batch:counts[self.rows[i]['canonical_work']]+=1;values=[counts[name] for name in ('long','short','tiny')];self.assertLessEqual(max(values)-min(values),1)
 def test_targets_and_unselected_rows_cannot_change_schedule(self):
  original=list(work_balanced_batches(self.rows,list(range(12)),17,4,8));changed=[dict(r,target='opposite') for r in self.rows];changed[12]['canonical_work']='unselected'
  self.assertEqual(original,list(work_balanced_batches(changed,list(range(12)),17,4,8)))
 def test_invalid_inputs(self):
  for indices,updates,size in [([],1,1),([0,0],1,1),([99],1,1),([0],0,1),([0],1,0)]:
   with self.assertRaises(ValueError):list(work_balanced_batches(self.rows,indices,17,updates,size))
