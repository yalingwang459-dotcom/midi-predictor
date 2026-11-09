import unittest,torch
from training.register_written_attack import RegisterWrittenModel
from training.history_readout import HistoryReadout

class ReadoutTests(unittest.TestCase):
 def test_zero_residual_preserves_parent(self):
  torch.manual_seed(17);old=RegisterWrittenModel(12,14);x=torch.zeros(2,4,9);x[:,:,0]=127;n=torch.tensor([4,2]);expected=old(x,n)
  for mode in ['last','history']:
   m=HistoryReadout(12,14,mode);m.load_state_dict(old.state_dict(),strict=False)
   self.assertTrue(all(torch.equal(a,b) for a,b in zip(expected,m(x,n))))
 def test_uniform_history_uses_only_valid_positions(self):
  m=HistoryReadout(2,2,'history');x=torch.arange(2*3*48,dtype=torch.float32).reshape(2,3,48);n=torch.tensor([3,1]);last=torch.zeros(2,48);pooled=m.pool(x,n,last)
  self.assertTrue(torch.allclose(pooled[0],x[0].mean(0),atol=1e-5,rtol=1e-6));self.assertTrue(torch.equal(pooled[1],x[1,0]))
  x[1,1:]=999999;self.assertTrue(torch.equal(pooled,m.pool(x,n,last)))
 def test_padding_does_not_change_prediction_after_learning(self):
  m=HistoryReadout(3,3,'history');torch.nn.init.eye_(m.readout.weight);torch.nn.init.normal_(m.query);x=torch.zeros(2,4,9);x[:,:,0]=127;n=torch.tensor([4,2]);before=m(x,n);x[1,2:,0]=0;x[1,2:,2:]=123
  self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,m(x,n))))
if __name__=='__main__':unittest.main()
