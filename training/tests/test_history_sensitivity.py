import copy,unittest
import torch
from training.history_sensitivity import reset_history_queries,embedded_past_gradient
from training.persistent_attack_memory import PersistentAttackModel,completed_features
from training.tests.test_long_attack_window import history

class HistorySensitivityTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(17);self.model=PersistentAttackModel(2,2,2);self.seq=completed_features(history(20))
 def test_full_history_matches_native_queries(self):
  for a,b in zip(self.model.queries(self.seq,[0,3,19]),reset_history_queries(self.model,self.seq,[0,3,19],20)):self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-6))
 def test_removed_history_does_not_reenter_short_query(self):
  changed=copy.deepcopy(self.seq);changed['pitch'][:15]=90
  for a,b in zip(reset_history_queries(self.model,self.seq,[19],4),reset_history_queries(self.model,changed,[19],4)):self.assertTrue(torch.equal(a,b))
 def test_current_duration_is_hidden_in_ablation(self):
  changed=copy.deepcopy(self.seq);changed['timing'][19,-2:]=99
  for a,b in zip(reset_history_queries(self.model,self.seq,[19],8),reset_history_queries(self.model,changed,[19],8)):self.assertTrue(torch.equal(a,b))
 def test_local_gradient_is_finite_and_past_nonzero(self):
  result=embedded_past_gradient(self.model,self.seq,19,127);self.assertGreater(result['past_norm_sum'],0);self.assertTrue(all(0<=v<=1 for v in result['older_than'].values()))
