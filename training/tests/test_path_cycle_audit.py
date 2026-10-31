import unittest
from training.path_cycle_audit import block_cycle_summary
class PathCycleTest(unittest.TestCase):
 def test_transposed32note_cycle_is_not_hidden_by_longer_memory(self):
  anchor=(0,0,60,24,80);events=[];last=anchor
  for j in range(96):
   d=([1,0,-1,2]*8)[j%32];n=(last[0]+last[3],0,last[2]+d,12+j%4,80);events.append(n);last=n
  result=block_cycle_summary(anchor,events)
  self.assertEqual(result[3]['maximum_cycles'],3);self.assertEqual(result[3]['repeated_notes'],96)
 def test_varying_durations_break_exact_cycle(self):
  anchor=(0,0,60,24,80);events=[];last=anchor
  for j in range(96):
   n=(last[0]+last[3],0,60,1+j,80);events.append(n);last=n
  self.assertTrue(all(r['maximum_cycles']==1 for r in block_cycle_summary(anchor,events)))
if __name__=='__main__':unittest.main()
