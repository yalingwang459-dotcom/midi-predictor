import unittest
import torch
from training.exposure_note_model import ExposureNoteModel
from training.temporal_note_model import features
from training.contrastive_note_decode import scored_states,select_note

class ContrastTests(unittest.TestCase):
 def context(self):return [(0,0,60,12,80),(12,0,62,12,80)],[[14,0],[14,12]]
 def test_hidden_capture_preserves_scores_and_removes_hook(self):
  model=ExposureNoteModel().eval();notes,timing=self.context();x=torch.tensor([features(notes,timing,64)])
  with torch.no_grad():a=model(x);b,states,lengths=scored_states(model,x)
  for p,q in zip(a,b):torch.testing.assert_close(p,q)
  self.assertEqual(lengths.tolist(),[2]);self.assertEqual(tuple(states.shape),(1,64,128));self.assertEqual(len(model.rnn._forward_hooks),0)
 def test_alpha_zero_is_greedy_and_returns_one_valid_event(self):
  model=ExposureNoteModel().eval();n,t=self.context()
  with torch.no_grad():raw=model(torch.tensor([features(n,t,64)]))[0]
  note,phase,p=select_note(model,n,t,alpha=0);self.assertEqual(note[2],n[-1][2]+int(raw.argmax())-127);self.assertGreaterEqual(note[0],24);self.assertGreater(note[3],0)
 def test_training_or_invalid_config_rejected(self):
  m=ExposureNoteModel();n,t=self.context()
  with self.assertRaises(ValueError):select_note(m,n,t)
  m.eval()
  with self.assertRaises(ValueError):select_note(m,n,t,alpha=2)
