import copy
import http.client
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from training.multitrack_backend import prepare_accompaniment
from training.desktop_service import make_server,StudioEngines,replace_existing_service
from training.tests.test_desktop_service import request

class MultitrackRequestTests(unittest.TestCase):
    def test_decode_covers_requested_parts_using_logits_without_editing_input(self):
        # Protocol model only. Actual pretrained evidence is recorded separately.
        import torch
        from training.vendor.skytnt.midi_tokenizer import MIDITokenizerV2
        from training.multitrack_backend import MultitrackEngine
        tok=MIDITokenizerV2()
        class Protocol:
            def forward(self,x,cache):return torch.zeros((1,1,1))
            def forward_token(self,hidden,x,cache):
                return -2*torch.arange(tok.vocab_size,dtype=torch.float32).reshape(1,1,-1)
        engine=object.__new__(MultitrackEngine);engine.device=torch.device('cpu');engine.tokenizer=tok
        engine.model=Protocol();engine.lock=threading.Lock();engine.info={'model':'protocol-fixture'}
        value=request();value.update(bars=2,instruments=['guitar','bass','strings'])
        value['project']['tracks'][0]['notes']=value['project']['tracks'][0]['notes'][:1]
        before=copy.deepcopy(value);result=engine.generate(value)
        self.assertEqual(value,before)
        self.assertEqual([t['instrument'] for t in result['tracks']],value['instruments'])
        for track in result['tracks']:
            self.assertTrue(track['notes'])
            for bar in range(value['bars']):
                self.assertTrue(any(n['start_beat']<(bar+1)*4 and n['start_beat']+n['duration_beats']>bar*4 for n in track['notes']))
            active={}
            for note in track['notes']:
                self.assertGreaterEqual(note['start_beat'],0)
                self.assertLessEqual(note['start_beat']+note['duration_beats'],8)
                self.assertLessEqual(active.get(note['pitch'],-1),note['start_beat'])
                active[note['pitch']]=note['start_beat']+note['duration_beats']

    def test_region_instruments_and_original_are_preserved(self):
        value=request();value.update(bars=2,instruments=['guitar','bass','strings'])
        before=copy.deepcopy(value);p=prepare_accompaniment(value)
        self.assertEqual((p['start'],p['end']),(0,8))
        self.assertEqual(p['instruments'],['guitar','bass','strings'])
        self.assertEqual(value,before)
    def test_held_note_is_conditioned_but_not_edited(self):
        value=request();value.update(start_bar=2,bars=1,instruments=['bass'])
        value['project']['tracks'][0]['notes']=[dict(pitch=60,start_beat=3.5,duration_beats=1,velocity=80)]
        before=copy.deepcopy(value);p=prepare_accompaniment(value)
        self.assertEqual(p['source'][0]['start_beat'],4)
        self.assertEqual(p['source'][0]['duration_beats'],.5)
        self.assertEqual(value,before)
    def test_invalid_instrument_meter_region_and_capacity_rejected(self):
        for extra in [dict(instruments=[]),dict(instruments=['bass','bass']),dict(instruments=['unknown']),dict(bars=3),dict(start_bar=64,bars=2),dict(seed=True)]:
            value=request();value.update(extra)
            with self.assertRaises(ValueError):prepare_accompaniment(value)
        value=request();value['project']['numerator']=3
        with self.assertRaisesRegex(ValueError,'4/4'):prepare_accompaniment(value)
        value=request();value['start_bar']=5
        with self.assertRaisesRegex(ValueError,'没有主旋律'):prepare_accompaniment(value)
    def test_router_uses_distinct_model_and_rejects_unknown_task(self):
        class Engine:
            def __init__(self,name):self.info={'ready':True,'model':name};self.calls=[]
            def generate(self,value):self.calls.append(value);return self.info
        piano=Engine('piano-fixture');multi=Engine('multitrack-fixture');engine=StudioEngines(piano,multi)
        self.assertEqual(engine.generate({'task':'accompany'})['model'],'multitrack-fixture')
        self.assertEqual(engine.generate({})['model'],'piano-fixture')
        self.assertEqual((len(piano.calls),len(multi.calls)),(1,1))
        with self.assertRaises(ValueError):engine.generate({'task':'unsupported'})
        engine.lock.acquire()
        try:
            with self.assertRaises(RuntimeError):engine.generate({})
        finally:engine.lock.release()
    def test_old_service_refuses_accompaniment_before_generating(self):
        class Old:
            def generate(self,value):raise AssertionError('must not run piano generation')
        server=make_server(Old(),0);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
            value=request();value['task']='accompany'
            connection.request('POST','/continue',json.dumps(value),{'Content-Type':'application/json','X-Studio-Client':'native-v1'})
            response=connection.getresponse();body=json.loads(response.read());connection.close()
            self.assertEqual(response.status,422);self.assertIn('0.3',body['error'])
        finally:server.shutdown();server.server_close();worker.join()
    def test_service_replacement_never_stops_an_unrelated_listener(self):
        answers=[SimpleNamespace(stdout='123\n'),SimpleNamespace(stdout='python unrelated.py')]
        with patch('training.desktop_service.subprocess.run',side_effect=answers),patch('training.desktop_service.os.kill') as kill:
            with self.assertRaisesRegex(ValueError,'其他程序'):replace_existing_service(54329)
            kill.assert_not_called()

if __name__=='__main__':unittest.main()
