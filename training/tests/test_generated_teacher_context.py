import copy,unittest
import torch
from training.tokenizer import tid,encode_events
from training.generated_teacher_context import observed_only,observed_features,validate_generated_cache
from training.teacher_next_pitch import context_events

class GeneratedTeacherTests(unittest.TestCase):
 def row(self):
  tokens=[tid('BOS'),tid('CONDITION')]+encode_events([(i*12,0,60+i,12,80) for i in range(4)])+[tid('TARGET')]
  return dict(tokens=tokens+encode_events([(48,0,70,12,80)])+[tid('EOS')],target_start=len(tokens),context_notes=4,observed_timing=[[14,i*12] for i in range(4)],style='classical',target_pitch=70)
 def test_future_tokens_and_metadata_removed(self):
  row=self.row();before=copy.deepcopy(row);a=observed_only(row);row['tokens'][row['target_start']:]=[-999,'bad future'];row['target_pitch']=0
  self.assertEqual(a,observed_only(row));self.assertNotIn('target_pitch',a);self.assertEqual(len(a['tokens']),a['target_start']);self.assertEqual(before['tokens'][:before['target_start']],a['tokens'])
  context_events(a)
 def test_pitches_changed_but_source_rhythm_and_prefix_preserved(self):
  r=self.row();a=observed_only(r,[60,70,72,74]);x=torch.tensor([observed_features(a)]);last=torch.tensor([74]);teacher=torch.zeros(1,128)
  validate_generated_cache([r],[0],x,last,teacher,['classical']);self.assertEqual(x[0,:4,0].tolist(),[60,70,72,74])
  torch.testing.assert_close(x[0,:,2:],torch.tensor(observed_features(r))[:,2:])
 def test_modified_unobserved_or_rhythm_fields_rejected(self):
  r=self.row();x=torch.tensor([observed_features(r)])
  for mutate in ('prefix','rhythm','last','style','teacher'):
   z=x.clone();last=torch.tensor([63]);teacher=torch.zeros(1,128);styles=['classical']
   if mutate=='prefix':z=torch.tensor([observed_features(observed_only(r,[50,61,62,63]))])
   if mutate=='rhythm':z[0,1,2]=24
   if mutate=='last':last[0]=64
   if mutate=='style':styles=['pop_song']
   if mutate=='teacher':teacher[0,0]=float('nan')
   with self.assertRaises(ValueError):validate_generated_cache([r],[0],z,last,teacher,styles)
 def test_invalid_generated_pitch_rejected(self):
  for pitches in ([60],[-1,60,61,62],[60,61,62,128]):
   with self.assertRaises(ValueError):observed_only(self.row(),pitches)
