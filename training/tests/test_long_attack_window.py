import copy,unittest
import torch
from training.long_attack_window import window_batch,WindowAttackModel
from training.past_duration_timeline import duration_batch

def history(n):return [dict(pitch=60+i%5,role='note_attack',onset_quarters=str(i),meter=[4,4],bar_position_quarters=str(i%4),known_duration_quarters='1') for i in range(n)]
class LongWindowTests(unittest.TestCase):
 def test_64_matches_frozen_batch_bit_exact(self):
  h=[history(1),history(80)]
  for k,v in duration_batch(h).items():
   if torch.is_tensor(v):self.assertTrue(torch.equal(v,window_batch(h,64)[k]))
 def test_older_context_visible_only_in_long_arm(self):
  a=history(100);b=copy.deepcopy(a);b[10]['pitch']=80
  self.assertTrue(torch.equal(window_batch([a],64)['pitch'],window_batch([b],64)['pitch']));self.assertFalse(torch.equal(window_batch([a],128)['pitch'],window_batch([b],128)['pitch']))
 def test_current_duration_hidden_and_first_interval_reset(self):
  b=window_batch([history(140)],128)
  self.assertEqual(b['timing'][0,0,0:2].tolist(),[0.,0.]);self.assertEqual(b['timing'][0,-1,-2:].tolist(),[0.,0.])
 def test_model_state_same_and_short_inputs_equal(self):
  torch.manual_seed(17);a=WindowAttackModel(1,1,2,64);b=WindowAttackModel(1,1,2,128);b.load_state_dict(a.state_dict());x=window_batch([history(30)],64)
  for z,q in zip(a(x),b(x)):self.assertTrue(torch.equal(z,q))
