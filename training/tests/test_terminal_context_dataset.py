import unittest,copy
from training.terminal_context_dataset import full_terminal_dataset,return_directives
class TerminalDatasetTests(unittest.TestCase):
 def events(self,n=40):
  ev=[dict(kind='note',onset_quarters=str(i),duration_quarters='1',grace_offset_quarters='0',is_grace=False,pitch_midi=60+i%5,meter=[4,4],bar_position_quarters=str(i%4)) for i in range(n)];ev.append(dict(kind='bar',onset_quarters=str(n),mark='|.'));return ev
 def test_natural_prevalence_and_true_near_end_negatives(self):
  events=self.events();before=copy.deepcopy(events);data,end=full_terminal_dataset(events,'w','l','g');self.assertEqual(len(data),40);self.assertEqual(sum(x['label'] for x in data),1);self.assertEqual(sum(x['near_end'] for x in data),32);self.assertTrue(all(x['source_target_event_index'] is not None for x in data if x['near_end']));self.assertEqual(events,before)
 def test_terminal_features_only_observed_past(self):
  rows,end=full_terminal_dataset(self.events(),'w','l','g');self.assertEqual(rows[-1]['source_previous_event_index'],39);self.assertIsNone(rows[-1]['source_target_event_index']);self.assertEqual(len(rows[-1]['view'][0]),9);self.assertEqual(rows[-1]['observed'][-1]['pitch'],64)
 def test_written_returns_are_flagged_not_reinterpreted(self):
  self.assertTrue(return_directives('Da Capo.'));self.assertTrue(return_directives('D.C. al Fine'));self.assertTrue(return_directives('\\dalSegno'));self.assertFalse(return_directives('definition of final note'))
if __name__=='__main__':unittest.main()
