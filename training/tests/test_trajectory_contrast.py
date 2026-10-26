import unittest,torch
from training.trajectory_contrast import build_pairs,trajectory_scores,contrast_loss
from training.tests.test_event_history_training import RecordedModel

class TrajectoryContrastTests(unittest.TestCase):
 def fixture(self):
  x=torch.zeros(2,64,7,dtype=torch.long)
  for i in range(8):x[:,i]=torch.tensor([60,127,12,0,8,14,i*12%96])
  return x
 def test_negative_context_does_not_depend_on_source_suffix(self):
  x=self.fixture();changed=x.clone();changed[:,4:8]=torch.tensor([80,233,36,12,4,23,7]);a=RecordedModel();b=RecordedModel();pa=build_pairs(a,x,4);pb=build_pairs(b,changed,4)
  torch.testing.assert_close(pa['negative_states'],pb['negative_states']);torch.testing.assert_close(pa['negative_labels'],pb['negative_labels']);self.assertFalse(torch.equal(pa['positive_labels'],pb['positive_labels']))
 def test_genuine_same_pitch_source_music_is_preserved(self):
  x=self.fixture();original=x.clone();model=RecordedModel().eval();pairs=build_pairs(model,x,4);self.assertTrue((pairs['positive_labels'][:,:,0]==127).all());self.assertFalse(model.training);torch.testing.assert_close(x,original)
  for s in range(4):self.assertEqual(int((pairs['positive_states'][0,s,:,2]>0).sum()),4+s)
 def test_scores_are_sums_of_normalized_event_probabilities(self):
  m=RecordedModel();pairs=build_pairs(m,self.fixture(),4);joint,imitation=trajectory_scores(m,pairs['positive_states'],pairs['positive_labels']);manual=[]
  for s in range(4):
   z=m(pairs['positive_states'][:,s]);manual.append(sum(torch.log_softmax(a,-1).gather(1,pairs['positive_labels'][:,s,j:j+1]).squeeze(1) for j,a in enumerate(z)))
  torch.testing.assert_close(joint,torch.stack(manual).sum(0));self.assertTrue(m.training);imitation.mean().backward();self.assertIsNotNone(m.logits.grad)
 def test_reference_relative_pair_objective_and_gradient(self):
  p=torch.tensor([-20.],requires_grad=True);n=torch.tensor([-10.],requires_grad=True);loss=contrast_loss(p,n,p.detach(),n.detach());self.assertAlmostEqual(float(loss.detach()),.69314718,places=6);loss.backward();self.assertLess(float(p.grad),0);self.assertGreater(float(n.grad),0)
  improved=contrast_loss(torch.tensor([-15.]),n.detach(),p.detach(),n.detach());self.assertLess(float(improved),float(loss.detach()))
 def test_invalid_inputs_rejected(self):
  with self.assertRaises(ValueError):build_pairs(RecordedModel(),self.fixture(),8)
  with self.assertRaises(ValueError):contrast_loss(torch.zeros(1),torch.zeros(2),torch.zeros(1),torch.zeros(1))
