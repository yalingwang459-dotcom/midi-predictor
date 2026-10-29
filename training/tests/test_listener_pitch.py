import importlib.util
from pathlib import Path
import unittest
import torch
spec=importlib.util.spec_from_file_location('listener',Path(__file__).resolve().parents[2]/'scripts/train-listener-pitch.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ListenerPitchTest(unittest.TestCase):
 def test_own_history_and_future_pitch_not_input(self):
  events=[[i*24,0,60+i%3,12,80] for i in range(32)]
  changed=[n.copy() for n in events];changed[9][2]=65
  c=dict(id='x',phase='fit',source_split='train',source_row=0,composition='a',candidates=[dict(letter='A',events=events),dict(letter='B',events=changed)])
  rows={'train':[dict(composition_id='a',observed_timing=[[14,i*24%96] for i in range(32)])]}
  labels=dict(schema='midi-listening-v43',cases=[dict(id='x',ratings={'A':'natural','B':'unnatural'})])
  pairs=module.paths({'cases':[c]},rows,labels,'fit');a,b=pairs[0][1]
  self.assertTrue(torch.equal(a[0][:2],b[0][:2]))
  self.assertFalse(torch.equal(a[0][2],b[0][2]))
  self.assertNotEqual(a[1][1],b[1][1])
 def test_scoring_retains_gradients_and_mode(self):
  class Tiny(torch.nn.Module):
   def __init__(self):
    super().__init__();self.w=torch.nn.Parameter(torch.zeros(255))
   def forward(self,x):return [self.w.expand(len(x),-1)]
  m=Tiny();x=torch.zeros(24,64,7,dtype=torch.long)
  pairs=[({},[(x,torch.zeros(24,dtype=torch.long)),(x,torch.ones(24,dtype=torch.long))])]
  score=module.margins(m,pairs);score.sum().backward()
  self.assertTrue(m.training);self.assertEqual(float(m.w.grad[0]),24);self.assertEqual(float(m.w.grad[1]),-24)
