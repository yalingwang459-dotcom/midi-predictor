import unittest,copy
from training.learnability_subset import choose_subset
class Subset(unittest.TestCase):
 def fixture(self):
  rows=[dict(canonical_work='ab'[i%2],source_line='l',source_target_event_index=i,observed=[0]*8,target=i) for i in range(12)];views=[[[i,0.,0.]]*8 for i in range(12)];return rows,views
 def test_selection_uses_training_ids_not_target_values(self):
  rows,views=self.fixture();ids=list(range(10));first=choose_subset(rows,views,ids,6);changed=copy.deepcopy(rows)
  for row in changed:row['target']=-999
  self.assertEqual(first,choose_subset(changed,views,ids,6));self.assertTrue(set(first)<=set(ids));self.assertEqual(sum(rows[i]['canonical_work']=='a' for i in first),3)
 def test_duplicate_features_never_selected_twice(self):
  rows,views=self.fixture();views[1]=views[0];chosen=choose_subset(rows,views,list(range(12)),10);self.assertFalse(0 in chosen and 1 in chosen)
 def test_insufficient_inputs_rejected(self):
  rows,views=self.fixture()
  with self.assertRaises(ValueError):choose_subset(rows,views,[0],2)
if __name__=='__main__':unittest.main()
