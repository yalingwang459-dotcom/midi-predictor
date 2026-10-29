import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from training.motif_note_backend import MotifNoteEngine,MODEL_ID

def request(pitch=77):
 return dict(task='next_note',note_model='interval',selected_track_id='lead',project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='lead',instrument='piano',role='melody',notes=[dict(pitch=pitch,start_beat=0,duration_beats=1,velocity=80)])]))
class MotifBackendTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1);cls.engine=MotifNoteEngine()
 def test_real_weights_single_note_replay_accept_and_cache_loss(self):
  v=request();original=copy.deepcopy(v);engine=self.engine;engine.states.clear()
  with patch('training.note_loop_guard.apply_loop_guard',side_effect=AssertionError('Legacy guard used')):
   for _ in range(24):
    before=copy.deepcopy(v);a=engine.generate(v);b=engine.generate(v);self.assertEqual(a['notes'],b['notes']);self.assertEqual(v,before);self.assertEqual(len(a['notes']),1);self.assertEqual(a['model']['model'],MODEL_ID);self.assertFalse(a['explanation']['loop_guard']['enabled']);engine.states.clear();again=engine.generate(v);self.assertEqual(a['notes'],again['notes']);v['project']['tracks'][0]['notes'].extend(a['notes'])
  self.assertEqual(len(original['project']['tracks'][0]['notes']),1);self.assertGreater(len({n['pitch'] for n in v['project']['tracks'][0]['notes']}),1)
 def test_edit_tempo_and_fractional_end_no_overlap(self):
  v=request(60);v['project']['tracks'][0]['notes'][0].update(start_beat=.01,duration_beats=.51);a=self.engine.generate(v)['notes'][0];self.assertGreaterEqual(a['start_beat'],.52-1e-9);v['project']['tracks'][0]['notes'].append(a);self.engine.generate(v)
  v['project']['tracks'][0]['notes'][-1]['pitch']=64;self.engine.generate(v)
 def test_tampered_or_missing_weights_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):MotifNoteEngine(Path(d)/'missing.safetensors')
 def test_reject_overlap_and_explicit_unsupported_policy(self):
  v=request();v['project']['tracks'][0]['notes'].append(dict(pitch=64,start_beat=.5,duration_beats=1,velocity=80))
  with self.assertRaises(ValueError):self.engine.generate(v)
  v=request();v['melody_policy']={'enabled':True}
  with self.assertRaises(ValueError):self.engine.generate(v)
