import copy,unittest
from training.source_context_candidate import candidate_contexts

def note(p,t,d='1',kind='note'):
 return dict(kind=kind,onset_quarters=str(t),duration_quarters=d,grace_offset_quarters='0',is_grace=False,pitch_midi=p,meter=[4,4],bar_position_quarters=str(t))
class CandidateContextTests(unittest.TestCase):
 def test_future_mutation_cannot_change_input(self):
  a=[note(60,0),note(62,1),note(64,2)];b=copy.deepcopy(a);b[-1]['pitch_midi']=90
  x=candidate_contexts(a)['contexts'];y=candidate_contexts(b)['contexts'];self.assertEqual(x[1]['input'],y[1]['input']);self.assertNotEqual(x[1]['target'],y[1]['target'])
 def test_chord_censors_without_skipping(self):
  r=candidate_contexts([note(60,0),note(62,1),note(65,1),note(67,2),note(69,3)])['contexts'];self.assertIsNone(r[0]['target']);self.assertIsNone(r[1]['input']);self.assertEqual(len(r[2]['input']['observed']),1)
 def test_zero_pitch_and_no_end_label(self):
  r=candidate_contexts([note(1,0),note(0,1)])['contexts'];self.assertEqual(r[0]['target']['pitch'],0);self.assertIsNone(r[-1]['target'])
 def test_explicit_rest_preserved(self):
  r=candidate_contexts([note(60,0),note(None,1,kind='rest'),note(62,2)])['contexts'];self.assertEqual(r[0]['target']['wait_quarters'],'1');self.assertEqual(r[1]['input']['observed'][1]['role'],'rest')
 def test_no_invented_gap(self):
  r=candidate_contexts([note(60,0),note(62,2)])['contexts'];self.assertIsNone(r[0]['target']);self.assertEqual(len(r[1]['input']['observed']),1)
 def test_window_interval_reset(self):
  r=candidate_contexts([note(60+i%3,i) for i in range(66)])['contexts'][-1];self.assertEqual(len(r['input']['features']),64);self.assertEqual(r['input']['features'][0][0],255)
