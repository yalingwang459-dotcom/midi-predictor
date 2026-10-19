import copy
import http.client
import json
import threading
import unittest
from unittest.mock import patch
from training.desktop_service import prepare_request, convert_result, make_server
from training.tokenizer import TOKENS, TPB


def request():
    def track(ident, role, pitch):
        return dict(id=ident, role=role, instrument='piano', notes=[dict(pitch=pitch, start_beat=i, duration_beats=.5, velocity=80) for i in range(4)])
    return dict(project=dict(version=1, tempo=80, numerator=4, denominator=4, tracks=[track('lead','melody',60),track('other','bass',36)]), selected_track_id='lead', bars=1)


class DesktopServiceTests(unittest.TestCase):
    def test_unexpected_inference_failure_reports_type_and_logs_traceback(self):
        class BrokenEngine:
            def generate(self, value):
                raise TypeError('diagnostic fixture details')
        server=make_server(BrokenEngine(),0)
        worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
        try:
            with patch('training.desktop_service.traceback.print_exc') as log:
                connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                connection.request('POST','/continue',json.dumps(request()),
                    {'Content-Type':'application/json','X-Studio-Client':'native-v1'})
                response=connection.getresponse(); body=json.loads(response.read()); connection.close()
                self.assertEqual(response.status,500)
                self.assertIn('TypeError',body['error'])
                self.assertNotIn('diagnostic fixture details',body['error'])
                log.assert_called_once_with()
        finally:
            server.shutdown(); server.server_close(); worker.join()
    def test_real_conditions_no_target_leak_or_score_mutation(self):
        value=request(); original=copy.deepcopy(value)
        prepared=prepare_request(value)
        self.assertEqual(value,original)
        self.assertEqual((prepared['start'],prepared['end']),(4,8))
        names=[TOKENS[i] for i in prepared['row']['tokens']]
        self.assertEqual(names[-1],'TARGET')
        self.assertIn('TRACK_1',names)
        self.assertIn('PITCH_36',names)
        self.assertEqual(prepared['track_ids'],['lead','other'])
        self.assertEqual(prepared['row']['target_start'],len(names))
        value['project']['tracks'][0]['notes'][0]['pitch']=65
        self.assertNotEqual(prepare_request(value)['row']['tokens'],prepared['row']['tokens'])
    def test_output_maps_back_to_absolute_beats_and_rejects_wrong_track_overlap(self):
        prepared=prepare_request(request())
        result=convert_result(prepared,{'timing':{}},[(4*TPB,0,67,12,84)])
        self.assertEqual(result['notes'][0]['start_beat'],4)
        self.assertEqual(result['notes'][0]['duration_beats'],.5)
        with self.assertRaises(ValueError): convert_result(prepared,{'timing':{}},[(96,1,67,12,84)])
        with self.assertRaises(ValueError): convert_result(prepared,{'timing':{}},[(96,0,67,24,84),(100,0,67,24,84)])
        with self.assertRaises(ValueError): convert_result(prepared,{'timing':{}},[(0,0,67,12,84)])
    def test_context_overflow_empty_bad_notes_rejected(self):
        value=request(); value['project']['tracks'][0]['notes']=[]
        with self.assertRaises(ValueError): prepare_request(value)
        value=request(); value['project']['tracks'][0]['notes'][0]['pitch']=True
        with self.assertRaises(ValueError): prepare_request(value)
        value=request(); template=value['project']['tracks'][1]
        for i in range(4): value['project']['tracks'].append({**copy.deepcopy(template),'id':'extra'+str(i)})
        with self.assertRaisesRegex(ValueError,'5个声部'): prepare_request(value)
    def test_untrained_checkpoint_is_rejected(self):
        import tempfile
        import torch
        from pathlib import Path
        from training.predict import load_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'untrained.pt'
            torch.save({'format_version':1,'vocabulary':TOKENS,'metadata':{'ready_for_evaluation':False},'step':0},path)
            with self.assertRaisesRegex(ValueError,'拒绝随机初始化'):
                load_checkpoint(path,'cpu')
    def test_selected_track_constraint_uses_model_logits_and_preserves_conditions(self):
        import torch
        from types import SimpleNamespace
        from training.predict import predict
        from training.tokenizer import tid
        prepared=prepare_request(request()); row=prepared['row']; before=list(row['tokens'])
        forced=[tid(n) for n in ['POS_96','TRACK_0','PITCH_67','DUR_12','VEL_8','EOS']]
        class ProtocolModel:
            cfg=SimpleNamespace(context=1536)
            calls=0
            def __call__(self,tokens,**kwargs):
                logits=torch.full((1,1,len(TOKENS)),-1000.)
                logits[0,0,forced[self.calls]]=0
                self.calls+=1
                return logits,None
        header,notes=predict(ProtocolModel(),row,torch.device('cpu'),allowed_tracks=[0])
        self.assertEqual(notes,[(96,0,67,12,68)])
        self.assertEqual(row['tokens'],before)
        with self.assertRaisesRegex(ValueError,'轨道'):
            predict(ProtocolModel(),row,torch.device('cpu'),allowed_tracks=[9])
    def test_http_loopback_browser_denial_and_errors(self):
        # Protocol fixture only: this is NOT evidence of model quality/inference.
        class Fixture:
            info={'ready':True,'model':'protocol-test-fixture'}
            def generate(self,value):
                prepared=prepare_request(value)
                return convert_result(prepared,{'timing':{}},[(96,0,67,12,84)])
        server=make_server(Fixture(),0)
        worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
        try:
            def call(method,path,body=None,headers=None):
                connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                connection.request(method,path,body,headers or {})
                res=connection.getresponse(); result=(res.status,json.loads(res.read())); connection.close(); return result
            self.assertEqual(call('GET','/health')[0],200)
            self.assertEqual(call('GET','/health',headers={'Origin':'https://example.com'})[0],403)
            self.assertEqual(call('POST','/continue','{}')[0],403)
            headers={'X-Studio-Client':'native-v1','Content-Type':'application/json'}
            self.assertEqual(call('POST','/continue','{}',headers)[0],422)
            self.assertEqual(call('POST','/continue',json.dumps(request()),headers)[0],200)
        finally:
            server.shutdown(); server.server_close(); worker.join()
