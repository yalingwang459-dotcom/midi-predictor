import copy,unittest,torch
from training.source_transposition import transpose_batch
from training.register_written_attack import batch
from training.adjacent_written_attack import adjacent_features
class TranspositionTests(unittest.TestCase):
 def test_shift_matches_literal_shifted_source_and_preserves_labels(self):
  obs=[dict(role='note',pitch=60,written_duration_quarters='1'),dict(role='rest',pitch=None,written_duration_quarters='1'),dict(role='grace',pitch=62,written_duration_quarters='1/4')];r=dict(observed=obs,target=dict(role='note',pitch=65,written_duration_quarters='1'),target_intervening_timing=[]);tv=[[0.]*5]*3;view=[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(obs),tv,obs)];x,n,y,a=batch([r],[0],[view],{'UNKNOWN':0,'1':1},{'UNKNOWN':0,'0':1});before=x.clone();moved,anchor=transpose_batch(x,a,[5]);s=copy.deepcopy(r)
  for t in s['observed']+[s['target']]:
   if t['pitch'] is not None:t['pitch']+=5
  v=[p+b+[0. if t['pitch'] is None else t['pitch']/127.] for p,b,t in zip(adjacent_features(s['observed']),tv,s['observed'])];xx,nn,yy,aa=batch([s],[0],[v],{'UNKNOWN':0,'1':1},{'UNKNOWN':0,'0':1});torch.testing.assert_close(moved,xx,rtol=0,atol=1e-7);self.assertTrue(torch.equal(anchor,aa));self.assertTrue(torch.equal(y,yy));self.assertTrue(torch.equal(x,before));self.assertTrue(torch.equal(x[:,:,:8],moved[:,:,:8]))
 def test_padding_and_silence_are_not_transposed(self):
  x=torch.zeros(2,3,9);x[:,:,1]=5;x[0,0,1]=0;x[0,0,8]=60/127;x[1,0,1]=1;x[1,0,8]=70/127;x[0,1,1]=2;y,a=transpose_batch(x,torch.tensor([60,70]),[-5,5]);self.assertEqual(float(y[0,1,8]),0);self.assertTrue(torch.equal(y[:,2],x[:,2]));self.assertEqual(a.tolist(),[55,75])
 def test_invalid_or_fractional_offsets_rejected(self):
  x=torch.zeros(1,1,9);x[:,:,8]=1
  for offset in [1,.5]:
   with self.assertRaises(ValueError):transpose_batch(x,torch.tensor([127]),[offset])
