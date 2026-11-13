import copy,unittest
import torch
from training.typed_attack_rollout import inference_batch,rollout
from training.observed_meter import vector

class FixedHeads(torch.nn.Module):
 def __init__(self,classes):super().__init__();self.classes=classes;self.calls=[]
 def forward(self,b):
  self.calls.append(copy.deepcopy(b));heads=[]
  for c,size in zip(self.classes,[255,2,2,2,2]):
   h=torch.full((1,size),-10.);h[0,c]=10;heads.append(h)
  return heads

class TypedRolloutTests(unittest.TestCase):
 def setUp(self):
  self.tokens=[dict(role='note_attack',pitch=60,written_duration_quarters='1')];self.clocks=[vector([4,4],'0')];self.state=dict(pitch=60,is_grace=False,pending_tie=False,onset_quarters='0',written_duration_quarters='1',bar_position_quarters='0')
 def run_model(self,classes,durations=['1','2'],waits=['0','1'],deltas=['1','2'],steps=4):
  m=FixedHeads(classes);return m,rollout(m,self.tokens,self.clocks,self.state,[4,4],durations,waits,deltas,steps)
 def test_repeats_preserved_and_self_fed_without_targets(self):
  m,r=self.run_model([127,0,0,0,0],steps=24)
  self.assertEqual(len(r['events']),24);self.assertEqual({e['pitch'] for e in r['events']},{60});self.assertEqual(r['stop'],'horizon_completed');self.assertNotIn('labels',m.calls[-1]);self.assertEqual(int(m.calls[-1]['lengths'][0]),24);self.assertEqual(self.tokens[0]['pitch'],60)
 def test_overlap_and_head_disagreement_recorded_not_fixed(self):
  _,r=self.run_model([127,0,1,0,0]);self.assertTrue(r['diagnostics'][1]['overlap']);self.assertTrue(r['diagnostics'][1]['silence_head_disagrees']);self.assertEqual(r['events'][1]['notated_duration_quarters'],'2')
 def test_grace_and_out_of_range_exposed(self):
  _,r=self.run_model([127,1,0,0,0]);self.assertEqual(r['stop'],'unsupported_grace_timing');self.assertEqual(r['events'],[])
  _,r=self.run_model([254,0,0,0,0]);self.assertEqual(r['stop'],'invalid_raw_output')
 def test_rest_clock_exact_and_input_unmutated(self):
  before=copy.deepcopy(self.tokens);m,r=self.run_model([127,0,0,1,1],steps=2)
  self.assertEqual([e['onset_quarters'] for e in r['events']],['2','4']);self.assertEqual(m.calls[1]['role'].tolist(),[[0,3,0]]);self.assertEqual(self.tokens,before)
