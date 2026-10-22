import copy,unittest
import torch
from training.interval_note_model import IntervalNoteModel,features,dataset,unpack
from training.single_note_training import samples
class IntervalNoteTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(2)
 def row(self):
  notes=[dict(pitch=p,start_beat=i,duration_beats=.5,velocity=80) for i,p in enumerate([60,64,67,65])]
  return list(samples(notes,'work'))[-1]
 def test_target_is_not_input(self):
  row=self.row();changed=copy.deepcopy(row)
  from training.tokenizer import tid
  changed['tokens'][row['target_start']+2]=tid('PITCH_71')
  x,y,*_=dataset([row]);xx,yy,*_=dataset([changed])
  self.assertTrue(torch.equal(x,xx));self.assertFalse(torch.equal(y,yy))
 def test_short_history_and_joint_heads(self):
  x,y,*_=dataset([self.row()]);model=IntervalNoteModel().eval()
  with torch.inference_mode():out=model(x)
  self.assertEqual([tuple(o.shape) for o in out],[(1,255),(1,769),(1,769),(1,16)])
  self.assertEqual(tuple(x.shape),(1,16,5))
  self.assertEqual(y[0,0].item(),125)
 def test_pitch_bounds_only_not_music_mask(self):
  notes=[(0,0,0,12,80)];x=torch.tensor([features(notes)])
  with torch.inference_mode():scores=IntervalNoteModel().eval()(x)[0][0]
  self.assertTrue((scores[:127]<-1e8).all())
  self.assertGreater(scores[127].item(),-1e8) # same note remains legal
  self.assertGreater(scores[128].item(),-1e8) # upward semitone remains legal
 def test_history_is_bounded(self):
  self.assertEqual(len(features([(i*24,0,60,12,80) for i in range(40)])),16)
