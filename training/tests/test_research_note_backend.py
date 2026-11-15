import copy,json,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from unittest.mock import patch
import torch
from training.research_note_backend import ResearchNoteEngine,ResearchEngines,manifest,prepare_history

def request():
 return dict(task='next_note',note_model='research-control-17',project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='a',role='melody',instrument='piano',notes=[dict(pitch=60,start_beat=0,duration_beats=.5,velocity=80)])]),selected_track_id='a')
class ResearchBackendTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_all_six_pinned_models_load_and_return_one_raw_note(self):
  engines=ResearchEngines(Path('/tmp/no-model-cache'))
  for key in manifest()['profiles']:
   value=request();value['note_model']=key;before=copy.deepcopy(value);r=engines.generate(value)
   self.assertEqual(value,before);self.assertEqual(len(r['notes']),1);self.assertEqual(r['model']['model'],key);self.assertFalse(r['music_quality_verified']);self.assertFalse(r['explanation']['loop_guard']['enabled']);self.assertEqual(r['notes'][0]['velocity'],80)
 def test_preview_not_accepted_context_and_edit_invalidates_cache(self):
  engine=ResearchNoteEngine('research-progress-17');value=request();value['note_model']='research-progress-17';a=engine.generate(value);b=engine.generate(value)
  self.assertEqual(a['notes'],b['notes']);self.assertEqual(b['explanation']['backend_mode'],'unchanged_context');self.assertEqual(b['context_notes'],1)
  value['project']['tracks'][0]['notes'].append(a['notes'][0]);c=engine.generate(value);fresh=ResearchNoteEngine('research-progress-17').generate(value)
  self.assertEqual(c['explanation']['backend_mode'],'appended_context');self.assertEqual(c['notes'],fresh['notes']);self.assertEqual(engine.cache['count'],2)
  value['project']['tracks'][0]['notes'][0]['velocity']=70;d=engine.generate(value);self.assertEqual(d['explanation']['backend_mode'],'rebuilt_context')
 def test_full_history_and_chord_rejection(self):
  value=request();value['project']['tracks'][0]['notes']=[dict(pitch=60+i%3,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(40)]
  self.assertEqual(len(prepare_history(value)[3]),40)
  value['project']['tracks'][0]['notes'][1]['start_beat']=0
  with self.assertRaises(ValueError):prepare_history(value)
 def test_unknown_model_and_rules_do_not_silently_fallback(self):
  engine=ResearchEngines(Path('/tmp/no-model-cache'));value=request();value['note_model']='missing'
  with self.assertRaises(ValueError):engine.generate(value)
  value=request();value['loop_guard']=True
  with self.assertRaises(ValueError):engine.generate(value)
 def test_corrupt_weights_rejected_before_loading(self):
  spec=manifest()
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/spec['profiles']['research-control-17']['file']).write_bytes(b'corrupt')
   with patch('training.research_note_backend.ROOT',root),patch('training.research_note_backend.manifest',return_value=spec):
    with self.assertRaises(ValueError):ResearchNoteEngine('research-control-17')
 def test_real_http_protocol_and_error(self):
  from training.desktop_service import make_server
  server=make_server(ResearchEngines(Path('/tmp/no-model-cache')),0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base='http://127.0.0.1:'+str(server.server_port)
  try:
   with urllib.request.urlopen(base+'/health') as response:self.assertEqual(json.load(response)['research_protocol'],1)
   def call(value):return urllib.request.urlopen(urllib.request.Request(base+'/continue',data=json.dumps(value).encode(),headers={'Content-Type':'application/json','X-Studio-Client':'native-v1'}))
   with call(request()) as response:self.assertEqual(json.load(response)['model']['model'],'research-control-17')
   value=request();value['note_model']='unknown'
   with self.assertRaises(urllib.error.HTTPError) as e:call(value)
   self.assertEqual(e.exception.code,422)
  finally:server.shutdown();server.server_close();thread.join()
