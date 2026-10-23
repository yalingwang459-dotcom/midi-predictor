import copy,tempfile,unittest
from pathlib import Path
import torch
from training.interval_note_backend import IntervalNoteEngine,NoteEngines,prepare_interval,WEIGHT_SHA

class IntervalBackendTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(2);cls.engine=IntervalNoteEngine()
 def value(self,pitches=(60,64,67)):
  return dict(task='next_note',note_model='interval',selected_track_id='m',project=dict(version=1,tempo=80,numerator=4,denominator=4,
    tracks=[dict(id='m',instrument='piano',role='melody',notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(pitches)])]))
 def test_real_weight_one_note_and_original_unchanged(self):
  v=self.value();before=copy.deepcopy(v);r=self.engine.generate(v)
  self.assertEqual(v,before);self.assertEqual(len(r['notes']),1);self.assertEqual(r['model']['sha256'],WEIGHT_SHA)
  self.assertEqual(r['notes'][0]['pitch'],r['explanation']['ranked_candidates'][0]['pitch'])
  self.assertGreaterEqual(r['notes'][0]['start_beat'],1.5);self.assertGreater(r['notes'][0]['duration_beats'],0)
 def test_bad_weight_never_falls_back(self):
  with tempfile.TemporaryDirectory() as root:
   p=Path(root)/'bad.safetensors';p.write_bytes(b'bad')
   with self.assertRaises(ValueError):IntervalNoteEngine(p)
 def test_overlap_and_empty_rejected(self):
  v=self.value();v['project']['tracks'][0]['notes'][1]['start_beat']=0
  with self.assertRaises(ValueError):self.engine.generate(v)
  with self.assertRaises(ValueError):self.engine.generate(self.value(()))
 def test_bounds_at_project_end(self):
  v=self.value((60,));n=v['project']['tracks'][0]['notes'][0];n['start_beat']=255.4;n['duration_beats']=.5
  r=self.engine.generate(v)['notes'][0];self.assertLessEqual(r['start_beat']+r['duration_beats'],256.000001)
  n['start_beat']=255.5
  with self.assertRaises(ValueError):self.engine.generate(v)
 def test_repetition_is_visible_and_optional(self):
  v=self.value((79,79));a=self.engine.generate(v);v['reduce_repetition']=True;b=self.engine.generate(v)
  self.assertEqual(a['explanation']['pitch_candidates'],b['explanation']['pitch_candidates'])
  self.assertEqual(b['explanation']['repetition']['penalty_logits'],3)
 def test_default_router_does_not_load_legacy_and_never_falls_back(self):
  def fail():raise RuntimeError('explicit legacy load fixture')
  router=NoteEngines('/tmp/not-used-note-test',legacy_loader=fail)
  v=self.value();self.assertEqual(router.generate(v)['model']['model'],'interval-note-gru-v2');self.assertIsNone(router.legacy)
  v['note_model']='legacy'
  with self.assertRaisesRegex(RuntimeError,'explicit legacy'):router.generate(v)
  v['note_model']='invalid'
  with self.assertRaises(ValueError):router.generate(v)
 def test_context_limit(self):
  v=self.value(tuple(60+i%7 for i in range(40)));self.assertEqual(len(prepare_interval(v)[1]),16)
 def test_loading_legacy_does_not_block_new_model(self):
  import threading
  entered=threading.Event();release=threading.Event();done=[]
  class FakeLegacy:
   def generate(self,v):return {'fixture':True}
  def load():entered.set();release.wait(5);return FakeLegacy()
  router=NoteEngines('/tmp/not-used-note-test',legacy_loader=load)
  old=self.value();old['note_model']='legacy'
  worker=threading.Thread(target=lambda:done.append(router.generate(old)));worker.start()
  try:
   self.assertTrue(entered.wait(2));r=router.generate(self.value());self.assertEqual(r['model']['model'],'interval-note-gru-v2')
  finally:release.set();worker.join(5)
  self.assertEqual(done,[{'fixture':True}])
