import unittest
from training.quartet_span_trial import work_index,locate
class SamplerTests(unittest.TestCase):
 def test_every_real_target_has_one_position_in_work(self):
  lines=[dict(work='a',split='train_candidate',targets=[0]),dict(work='a',split='train_candidate',targets=[0,1,2]),dict(work='b',split='train_candidate',targets=[0,1])];index=work_index(lines);self.assertEqual([locate(index['a'],i) for i in range(4)],[(0,0),(1,0),(1,1),(1,2)]);self.assertEqual(locate(index['b'],1),(2,1))
 def test_reserved_and_outside_positions_rejected(self):
  with self.assertRaises(ValueError):work_index([dict(work='r',split='reserved_candidate',targets=[0])])
  e=work_index([dict(work='a',split='train_candidate',targets=[0])])['a']
  for p in [-1,1]:
   with self.assertRaises(ValueError):locate(e,p)
if __name__=='__main__':unittest.main()
