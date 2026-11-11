import copy,unittest
from training.causal_trace_contexts import causal_contexts,suffix_key
class CausalTraceContextsTests(unittest.TestCase):
 def setUp(self):
  self.row={'observed':[dict(role='note',pitch=60,written_duration_quarters='1')]};self.clock=[[0,1,.25,.25,1.6]];self.state=dict(meter=[4,4],phase_quarters='0');self.events=[dict(role='note',pitch=p,written_duration_quarters='1',wait_quarters='0') for p in [62,64,65]]
 def test_future_event_cannot_change_its_own_input(self):
  original=list(causal_contexts(self.row,self.clock,self.state,self.events));changed=copy.deepcopy(self.events);changed[1]['pitch']=90;other=list(causal_contexts(self.row,self.clock,self.state,changed));self.assertEqual(original[:2],other[:2]);self.assertNotEqual(original[2],other[2]);self.assertEqual(self.row['observed'][-1]['pitch'],60)
 def test_wait_is_observed_only_after_its_prediction(self):
  self.events[0]['wait_quarters']='1/2';contexts=list(causal_contexts(self.row,self.clock,self.state,self.events));self.assertEqual(len(contexts[0][1]),1);self.assertEqual([t['pitch'] for t in contexts[1][1]],[60,None,62]);self.assertEqual(contexts[1][0][-1][0],129)
 def test_crop_and_suffix_projections(self):
  events=self.events*30;contexts=list(causal_contexts(self.row,self.clock,self.state,events));self.assertEqual(len(contexts[-1][1]),64);self.assertIsNone(suffix_key(contexts[0][0],4,9));self.assertEqual(len(suffix_key(contexts[-1][0],4,8)),4*8*4)
