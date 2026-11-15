"""Router/HTTP isolation tests with stand-in arranger; not a weight quality test."""
import copy,json,threading,unittest,urllib.request
from pathlib import Path
from unittest.mock import Mock,patch
import torch
from training.research_note_backend import ResearchEngines
from training.tests.test_research_note_backend import request

class ResearchMultitrackTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def engine(self):return ResearchEngines(Path('/tmp/studio-routing-cache'))
 def value(self,task='accompany'):
  v=request();v.update(task=task,bars=1,start_bar=1,instruments=['guitar','bass']);return v
 def test_harmony_needs_no_arranger_load_or_download(self):
  e=self.engine()
  with patch('training.multitrack_backend.download_model') as download:
   r=e.generate(self.value('analyze_harmony'));self.assertEqual(r['kind'],'harmony');download.assert_not_called();self.assertIsNone(e.arranger)
 def test_invalid_arrangement_rejected_before_download(self):
  e=self.engine();v=self.value();v['instruments']=['invalid']
  with patch('training.multitrack_backend.download_model') as download:
   with self.assertRaises(ValueError):e.generate(v)
   download.assert_not_called()
 def test_cached_arranger_loaded_once_and_prediction_unchanged(self):
  e=self.engine();value=request();before=e.generate(value);v=self.value();original=copy.deepcopy(v)
  stub=Mock();stub.info=dict(model='stand-in');stub.generate.return_value=dict(kind='accompaniment',tracks=[])
  with patch('training.multitrack_backend.download_model',return_value=('config','weights')) as download,patch('training.multitrack_backend.MultitrackEngine',return_value=stub) as load:
   e.generate(v);e.generate(self.value('arrange_melody'))
   download.assert_called_once_with(e.cache,local_only=True);load.assert_called_once();self.assertEqual(stub.generate.call_count,2)
  self.assertEqual(v,original);self.assertEqual(e.generate(value)['notes'],before['notes']);self.assertTrue(e.info['multitrack_loaded'])
 def test_missing_cache_download_failure_can_retry_and_notes_still_work(self):
  e=self.engine();before=e.generate(request())
  with patch('training.multitrack_backend.download_model',side_effect=OSError('offline')) as download:
   for i in range(2):
    with self.assertRaisesRegex(ValueError,'下载或校验失败'):e.generate(self.value())
   self.assertEqual(download.call_count,4)
  self.assertIsNone(e.arranger);self.assertEqual(e.generate(request())['notes'],before['notes'])
 def test_busy_arranger_does_not_block_note_prediction(self):
  e=self.engine();e.arranger_lock.acquire()
  try:
   with self.assertRaisesRegex(RuntimeError,'正在准备或编配'):e.generate(self.value())
   self.assertEqual(e.generate(request())['kind'],'next_note')
  finally:e.arranger_lock.release()
 def test_real_http_routes_accompaniment_instead_of_old_service_rejection(self):
  from training.desktop_service import make_server
  e=self.engine();stub=Mock();stub.generate.return_value=dict(kind='accompaniment',tracks=[]);e.arranger=stub
  server=make_server(e,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
  try:
   base='http://127.0.0.1:'+str(server.server_port)
   with urllib.request.urlopen(base+'/health') as r:self.assertEqual(json.load(r)['multitrack_protocol'],1)
   req=urllib.request.Request(base+'/continue',data=json.dumps(self.value()).encode(),headers={'Content-Type':'application/json','X-Studio-Client':'native-v1'})
   with urllib.request.urlopen(req) as r:self.assertEqual(json.load(r)['kind'],'accompaniment')
   stub.generate.assert_called_once()
  finally:server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main()
