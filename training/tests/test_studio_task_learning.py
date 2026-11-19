import copy,unittest,torch
from training.studio_task_learning import make_vocab,prepare_line,short_query,labels_for
from training.midi_observation import midi_note_history,runtime_window_notes
from training.observed_attack_progress import ObservedProgressModel
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate
class StudioTaskTests(unittest.TestCase):
 def line(self):
  notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate((60,62,64))]
  return dict(split='train_candidate',notes=notes,history=midi_note_history(notes,[4,4]),meter=[4,4],targets=[dict(pitch_interval=2,pitch=p,role='note_attack',duration_quarters='1/2',silence_quarters='0',onset_delta_quarters='1/2') for p in (62,64)])
 def test_vocab_and_masks_do_not_modify_old_classes(self):
  line=self.line();old=dict(durations=['1'],waits=['0'],deltas=['1']);before=copy.deepcopy(old);v=make_vocab(old,[line]);self.assertEqual(old,before);self.assertEqual(v['durations'],['1','1/2']);prepare_line(line,v);self.assertEqual(line['batch']['labels'][:,0].tolist(),[129,129]);self.assertTrue(line['batch']['label_mask'].all())
 def test_development_cannot_expand_training_vocabulary(self):
  dev=self.line();dev['split']='development';dev['targets'][0]['duration_quarters']='97'
  with self.assertRaises(ValueError):make_vocab(dict(durations=['1'],waits=['0'],deltas=['1']),[dev])
 def test_short_query_equals_actual_runtime_observation(self):
  line=self.line();v=make_vocab(dict(durations=['1'],waits=['0'],deltas=['1']),[line]);prepare_line(line,v);model=ObservedProgressModel(2,1,2,False).eval();a=short_query(model,line,[1],[2]);notes,_=runtime_window_notes(line['notes'],1,2,[4,4]);_,b=model.cache_init(midi_note_history(notes,[4,4]));self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
  line['notes'][2]['pitch']=100;line['notes'][2]['start_beat']=float('nan');c=short_query(model,line,[1],[2]);self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,c)))
 def test_actual_MIDI_loss_updates_shared_memory(self):
  line=self.line();v=make_vocab(dict(durations=['1'],waits=['0'],deltas=['1']),[line]);prepare_line(line,v);m=ObservedProgressModel(2,1,2,False);opt=torch.optim.AdamW(m.parameters(),lr=.001);old=m.rnn.weight_ih_l0.detach().clone();loss=onset_attack_loss(short_query(m,line,[0,1],[1,2]),labels_for(line,[0,1]));loss.backward();opt.step();self.assertTrue(torch.isfinite(loss));self.assertFalse(torch.equal(old,m.rnn.weight_ih_l0))
 def result(self):
  sketches=[dict(case=str(i),prefix=[60,62,64],complete24=True,same4=False,same8=False,alternating8=False,constant_interval8=False,same_direction12=False) for i in range(12)];heads=[dict(head=k,accuracy=.5,cross_entropy=2.) for k in (0,2,4)]
  return dict(final=dict(sketches=sketches,development=[dict(requested_length=n,heads=copy.deepcopy(heads)) for n in (3,4)],source=dict(pitch_accuracy=.5,repeat_accuracy=.5,change_accuracy=.5)))
 def config(self):return dict(dev_lengths=[3,4],dev_pitch_accuracy_max_drop=.02,source_pitch_repeat_and_change_accuracy_max_drop=.02)
 def test_identical_training_is_not_effective(self):
  r=self.result();g=evaluate_gate(r,copy.deepcopy(r),self.config());self.assertTrue(g['all_screen_checks_passed']);self.assertFalse(g['pilot_effective'])
 def test_loop_shift_or_failure_fails_gate(self):
  c=self.result();c['final']['sketches'][0]['alternating8']=True;t=self.result();t['final']['sketches'][1]['same8']=True
  self.assertFalse(evaluate_gate(c,t,self.config())['pilot_effective']);t=self.result();t['final']['sketches'][0]['complete24']=False;self.assertFalse(evaluate_gate(c,t,self.config())['pilot_effective'])
 def test_real_resolved_case_still_requires_retention(self):
  c=self.result();c['final']['sketches'][0]['alternating8']=True;t=self.result();self.assertTrue(evaluate_gate(c,t,self.config())['pilot_effective']);t['final']['source']['repeat_accuracy']=.1;self.assertFalse(evaluate_gate(c,t,self.config())['pilot_effective'])
if __name__=='__main__':unittest.main()
