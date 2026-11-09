import unittest,torch
from torch.nn import functional as F
from training.joint_pitch_duration import JointPitchDuration

class JointTests(unittest.TestCase):
 def inputs(self):
  x=torch.zeros(2,3,9);x[:,:,0]=127;return x,torch.tensor([3,2]),torch.tensor([60,70])
 def test_zero_gate_matches_old_factorized_map_and_likelihood(self):
  m=JointPitchDuration(4,3,'coupled');x,n,a=self.inputs();h=m.encode(x,n);z=[head(h) for head in m.heads];j,r,w=m.scores(x,n,a);p=z[0].masked_fill((a[:,None]+torch.arange(255)[None,:]-127<0)|(a[:,None]+torch.arange(255)[None,:]-127>127),-1e9);y=torch.tensor([[127,2],[128,1]]);expected=F.cross_entropy(p,y[:,0])+F.cross_entropy(z[2],y[:,1]);self.assertTrue(torch.allclose(expected,F.cross_entropy(j.flatten(1),y[:,0]*4+y[:,1]),atol=1e-6));pred=m.predict(x,n,a);self.assertTrue(torch.equal(pred[:,0],p.argmax(-1)));self.assertTrue(torch.equal(pred[:,2],z[2].argmax(-1)))
 def test_control_remains_separable_but_coupled_can_represent_dependence(self):
  torch.manual_seed(17);m=JointPitchDuration(4,3,'separable');torch.nn.init.normal_(m.gate.bias);x,n,a=self.inputs();j,_,_=m.scores(x,n,a);p=j.flatten(1).softmax(-1).reshape(j.shape);self.assertTrue(torch.allclose(p,p.sum(2)[:,:,None]*p.sum(1)[:,None,:],atol=1e-6));m.mode='coupled';j,_,_=m.scores(x,n,a);p=j.flatten(1).softmax(-1).reshape(j.shape);self.assertFalse(torch.allclose(p,p.sum(2)[:,:,None]*p.sum(1)[:,None,:],atol=1e-6))
 def test_native_forward_requires_anchor_and_returns_joint_scores(self):
  m=JointPitchDuration(4,3,'coupled');x,n,a=self.inputs()
  with self.assertRaises(TypeError):m(x,n)
  self.assertTrue(all(torch.equal(u,v) for u,v in zip(m(x,n,a),m.scores(x,n,a))))
 def test_only_midi_bounds_masked_and_padding_is_ignored(self):
  m=JointPitchDuration(4,3,'coupled');x,n,a=self.inputs();a[:]=0;j,_,_=m.scores(x,n,a);self.assertTrue((j[:,:127,:]<-1e8).all());self.assertTrue((j[:,127:,:]>-1e8).all());before=m.predict(x,n,a);x[1,2:,0]=255;x[1,2:,2:]=123;self.assertTrue(torch.equal(before,m.predict(x,n,a)))
if __name__=='__main__':unittest.main()
