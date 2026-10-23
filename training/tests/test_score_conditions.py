import copy,unittest
import torch
from training.score_conditions import sounding_masks,UNKNOWN
from training.conditioned_note_model import ConditionedNoteModel,conditioned_dataset,mask_conditions
from training.single_note_training import samples

class ScoreConditionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(2)
 def row(self):
  notes=[dict(pitch=p,start_beat=i,duration_beats=.5,velocity=80) for i,p in enumerate([60,64,67,65])]
  row=list(samples(notes,'work'))[-1];row['score_conditions']=[[8,0,14,i*24,0,0] for i in range(row['context_notes'])];return row
 def test_future_other_voice_not_visible(self):
  before=[dict(notes=[dict(pitch=60,start_beat=0,duration_beats=1)])]
  after=copy.deepcopy(before);after[0]['notes'].append(dict(pitch=66,start_beat=5,duration_beats=1))
  self.assertEqual(sounding_masks(before,[0,.5,1]),sounding_masks(after,[0,.5,1]))
  self.assertEqual(sounding_masks(before,[1])[1],0)
 def test_target_pitch_not_in_conditions_or_inputs(self):
  from training.tokenizer import tid
  a=self.row();b=copy.deepcopy(a);b['tokens'][b['target_start']+2]=tid('PITCH_70')
  x,y,_,_,_,c=conditioned_dataset([a]);xx,yy,_,_,_,cc=conditioned_dataset([b])
  self.assertTrue(torch.equal(x,xx));self.assertTrue(torch.equal(c,cc));self.assertFalse(torch.equal(y,yy))
 def test_missing_harmony_not_faked_as_silence(self):
  c=torch.tensor([self.row()['score_conditions']]);out=mask_conditions(c,single_line=True)
  self.assertTrue((out[:,:,5]==4096).all());self.assertTrue((out[:,:,4]==2).all());self.assertTrue(torch.equal(c[:,:,0],out[:,:,0]))
 def test_unknown_signature_is_not_c_major(self):
  self.assertEqual(UNKNOWN[0],0);self.assertEqual(UNKNOWN[1],0)
  self.assertNotEqual(UNKNOWN[0],8) # no accidentals is a known signature, not unknown
 def test_annotation_count_rejected_and_heads_valid(self):
  row=self.row();x,y,_,_,_,c=conditioned_dataset([row]);model=ConditionedNoteModel().eval()
  with torch.inference_mode():out=model(x,c)
  self.assertEqual([tuple(o.shape) for o in out],[(1,255),(1,769),(1,769),(1,16)])
  row['score_conditions']=[]
  with self.assertRaises(ValueError):conditioned_dataset([row])
