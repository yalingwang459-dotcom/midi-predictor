import importlib.util,unittest
from pathlib import Path
from unittest.mock import patch
import torch
spec=importlib.util.spec_from_file_location('components',Path(__file__).resolve().parents[2]/'scripts/audit-feedback-components.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Fake(torch.nn.Module):
 def __init__(self):super().__init__();self.inputs=[]
 def forward(self,x):
  self.inputs.append(x.clone());heads=[torch.full((1,n),-20.) for n in (255,769,769,16)]
  for z,k in zip(heads,(128,0,24,10)):z[0,k]=20
  return heads
class FeedbackComponentsTest(unittest.TestCase):
 def fixture(self):return [(i*24,0,60+i%7,24,80) for i in range(32)],{'observed_timing':[[14,i*24%96] for i in range(32)]}
 def test_current_oracle_target_not_read_before_prediction(self):
  source,row=self.fixture();changed=list(source);n=changed[8];changed[8]=(n[0],n[1],n[2]+2,n[3],n[4]);a,b=Fake(),Fake()
  with patch.object(m,'unpack',return_value=(source,None)):out=m.intervention(a,row,False,False)
  with patch.object(m,'unpack',return_value=(changed,None)):m.intervention(b,row,False,False)
  self.assertTrue(torch.equal(a.inputs[0],b.inputs[0]));self.assertFalse(torch.equal(a.inputs[1],b.inputs[1]));self.assertNotIn('generated_pitch_patterns',out)
 def test_raw_matches_pitch_only_when_timing_features_equal(self):
  source,row=self.fixture();a,b=Fake(),Fake()
  with patch.object(m,'unpack',return_value=(source,None)):
   one=m.intervention(a,row,True,False);two=m.intervention(b,row,True,True)
  self.assertEqual(one['generated_pitch_patterns'],two['generated_pitch_patterns']);self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.inputs,b.inputs)))
