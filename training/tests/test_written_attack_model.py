import unittest,torch
from training.written_attack_model import WrittenAttackModel,observed_features
class WrittenPilot(unittest.TestCase):
 def test_input_allowlist_and_last_only(self):
  t=dict(role='note',pitch=60,written_duration_quarters='1/3');self.assertEqual(len(observed_features([t,t],True)),1)
  with self.assertRaises(ValueError):observed_features([dict(t,future_group_length=4)])
 def test_padding_does_not_change_prediction(self):
  torch.manual_seed(1);m=WrittenAttackModel(3,3).eval();x=torch.tensor([[[60.,0.,1.],[62.,0.,1.],[0.,5.,0.]]]);a=m(x,torch.tensor([2]));x[0,2]=torch.tensor([127.,1.,10.]);b=m(x,torch.tensor([2]))
  for u,v in zip(a,b):self.assertTrue(torch.equal(u,v))
if __name__=='__main__':unittest.main()
