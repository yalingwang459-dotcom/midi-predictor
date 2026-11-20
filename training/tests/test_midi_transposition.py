import copy,unittest,torch
from training.midi_transposition import transpose_prepared,valid_shifts
from training.batched_midi_queries import prepare_history
from training.midi_observation import midi_note_history
class TranspositionTests(unittest.TestCase):
 def test_matches_runtime_transposition_without_mutation(self):
  notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate((60,62,60,64))];p=prepare_history(midi_note_history(notes,[4,4]));before=copy.deepcopy(p);actual=transpose_prepared(p,7)
  for n in notes:n['pitch']+=7
  expected=prepare_history(midi_note_history(notes,[4,4]))
  for key in actual['sequence']:self.assertTrue(torch.equal(actual['sequence'][key],expected['sequence'][key]));self.assertTrue(torch.equal(p['sequence'][key],before['sequence'][key]))
  self.assertEqual(actual['visible'],expected['visible']);self.assertEqual((actual['sequence']['pitch'][1:]-actual['sequence']['pitch'][:-1]).tolist(),[2,-2,4])
 def test_bounds_include_target_without_clipping(self):
  p=dict(sequence=dict(pitch=torch.tensor([5,8])),visible=[.5,0]);self.assertEqual(valid_shifts(p,1),(0,5,7,12));self.assertNotIn(12,valid_shifts(p,120))
  with self.assertRaises(ValueError):transpose_prepared(p,-12)
  with self.assertRaises(ValueError):valid_shifts(p,128)
if __name__=='__main__':unittest.main()
