import unittest
import torch
from training.multistep_pitch_exposure import generated_pitch_history

class Spy(torch.nn.Module):
    def __init__(self):super().__init__();self.seen=[]
    def forward(self,x):
        self.seen.append(x.clone());z=torch.zeros(len(x),255);z[:,128]=1
        return [z]

class MultiExposureTests(unittest.TestCase):
    def fixture(self):
        x=torch.zeros(2,64,7,dtype=torch.long)
        for row,n in enumerate((5,7)):
            x[row,:n,0]=60;x[row,:n,1]=127;x[row,:n,2]=12;x[row,:n,5]=14
        return x,torch.tensor([[130,0,12,10],[125,0,12,10]])
    def test_causal_prefixes_and_generated_intervals(self):
        x,y=self.fixture();m=Spy();a,b,c=generated_pitch_history(m,x,y)
        self.assertTrue(m.training);self.assertEqual(c['generated_notes'],6)
        for j,seen in enumerate(m.seen):
            self.assertEqual((seen[:,:,2]>0).sum(-1).tolist(),[2+j,4+j])
            self.assertEqual(int(seen[0,1+j,0]),60+j)
        self.assertEqual(a[0,:5,0].tolist(),[60,60,61,62,63]);self.assertEqual(a[0,2:5,1].tolist(),[128]*3)
        torch.testing.assert_close(a[:,:,2:],x[:,:,2:]);self.assertEqual(b[:,0].tolist(),[127,122])
        self.assertEqual(x[0,:5,0].tolist(),[60]*5)
    def test_future_targets_never_change_generated_history(self):
        x,y=self.fixture();a,_,_=generated_pitch_history(Spy(),x,y);y[:,0]=140
        b,_,_=generated_pitch_history(Spy(),x,y);torch.testing.assert_close(a,b)
    def test_too_short_or_invalid_steps(self):
        x,y=self.fixture()
        for steps in (0,5,9):
            with self.assertRaises(ValueError):generated_pitch_history(Spy(),x,y,steps)
    def test_eval_mode_preserved(self):
        x,y=self.fixture();m=Spy().eval();generated_pitch_history(m,x,y);self.assertFalse(m.training)
