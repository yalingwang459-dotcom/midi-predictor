import unittest,torch
from training.causal_phrase_auxiliary import CausalPhraseModel,future_targets,auxiliary_loss
from training.observed_attack_progress import ObservedProgressModel
from training.persistent_attack_memory import completed_features
from training.visible_current_note import visible_vector
class CausalPhraseTests(unittest.TestCase):
 def history(self):return [dict(pitch=60+i,role='note_attack',onset_quarters=str(i),meter=[4,4],bar_position_quarters=str(i%4),known_duration_quarters='1',visible_local_duration_quarters='1',visible_outgoing_tie=False) for i in range(12)]
 def test_future_targets_and_end_masks(self):
  t=future_targets(self.history(),11);self.assertEqual(t['pitch'][0].tolist(),[129,131,135]);self.assertEqual(t['pitch'][-1].tolist(),[-100,-100,-100]);self.assertAlmostEqual(float(t['times'][0,0]),__import__('math').log(3),places=5)
  with self.assertRaises(ValueError):future_targets(self.history(),10)
 def test_export_exact_and_aux_not_used_at_inference(self):
  torch.manual_seed(11);a=CausalPhraseModel(3,3,3).eval();b=ObservedProgressModel(3,3,3,False).eval();b.load_state_dict(a.inference_state());h=self.history();seq=completed_features(h);v=torch.tensor([visible_vector(e) for e in h])
  with torch.no_grad():
   x=a.queries(seq,[2,5,9],v);y=b.queries(seq,[2,5,9],v);self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,y)))
   for p in a.future_pitch.parameters():p.fill_(999)
   for p in a.future_time.parameters():p.fill_(-999)
   z=a.queries(seq,[2,5,9],v);self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,z)))
 def test_future_input_and_current_completed_duration_masked(self):
  a=CausalPhraseModel(3,3,3).eval();h=self.history();seq=completed_features(h);v=torch.tensor([visible_vector(e) for e in h]);other={k:x.clone() for k,x in seq.items()};other['pitch'][3:]=10;other['timing'][3:]=100;other['timing'][2,-2:]=1000
  x=a.training_queries(seq,[2],v);y=a.training_queries(other,[2],v)
  self.assertTrue(all(torch.equal(i,j) for i,j in zip(x[0]+x[1]+[x[2]],y[0]+y[1]+[y[2]])))
 def test_training_auxiliary_reaches_shared_memory(self):
  a=CausalPhraseModel(3,3,3);h=self.history();seq=completed_features(h[:-1]);v=torch.tensor([visible_vector(e) for e in h[:-1]]);_,pitch,times=a.training_queries(seq,[0,2,4],v);loss=auxiliary_loss(pitch,times,future_targets(h,11),[0,2,4]);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertGreater(float(a.rnn.weight_ih_l0.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
