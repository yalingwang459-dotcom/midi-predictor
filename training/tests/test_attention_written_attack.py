import unittest,torch
from training.attention_written_attack import AttentionWrittenModel
from training.meter_written_attack import MeterWrittenModel
class AttentionWritten(unittest.TestCase):
 @torch.no_grad()
 def test_future_positions_cannot_change_earlier_outputs(self):
  torch.manual_seed(17);m=AttentionWrittenModel(11,6).eval();x=torch.zeros(1,4,8);x[:,:,0]=127;x[:,:,2]=1;n=torch.tensor([4]);a=m(x,n,True);x[0,2:,0]=180;x[0,2:,3:]=.7;b=m(x,n,True)
  for left,right in zip(a,b):self.assertTrue(torch.allclose(left[:,:2],right[:,:2],atol=1e-7,rtol=0))
 @torch.no_grad()
 def test_padding_and_prefix_equivalence(self):
  torch.manual_seed(29);m=AttentionWrittenModel(11,6).eval();x=torch.zeros(1,4,8);x[:,:,0]=127;x[:,:,2]=1;n=torch.tensor([2]);a=m(x,n);x[0,2:,0]=220;x[0,2:,3:]=10;b=m(x,n);c=m(x[:,:2],n)
  for left,right,short in zip(a,b,c):self.assertTrue(torch.allclose(left,right,atol=1e-7,rtol=0));self.assertTrue(torch.allclose(left,short,atol=1e-6,rtol=0))
 def test_common_module_initialization_and_small_capacity_gap(self):
  torch.manual_seed(17);gru=MeterWrittenModel(11,6);torch.manual_seed(17);attention=AttentionWrittenModel(11,6)
  for k,v in gru.state_dict().items():
   if k.startswith(('pitch.','role.','heads.')):self.assertTrue(torch.equal(v,attention.state_dict()[k]))
  a=sum(p.numel() for p in gru.parameters());b=sum(p.numel() for p in attention.parameters());self.assertLess(abs(a-b)/a,.01)
if __name__=='__main__':unittest.main()
