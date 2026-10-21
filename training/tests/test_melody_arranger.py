import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from training.melody_arranger import prepare_melody_arrangement,INSTRUMENTS
from training.desktop_service import StudioEngines
from training.tests.test_desktop_service import request

class MelodyArrangerTests(unittest.TestCase):
    def test_automatically_covers_selected_melody_and_preserves_every_input_track(self):
        value=request();value['task']='arrange_melody';value['chords']=['INVALID'];value['harmony_guidance']=True
        value['project']['tracks'][0]['notes']=[dict(pitch=67,start_beat=5.5,duration_beats=.75,velocity=80),dict(pitch=70,start_beat=13,duration_beats=.5,velocity=90)]
        before=copy.deepcopy(value);prepared=prepare_melody_arrangement(value)
        self.assertEqual((prepared['start'],prepared['end']),(4,16));self.assertEqual(prepared['instruments'],INSTRUMENTS)
        self.assertFalse(prepared['guided']);self.assertIsNone(prepared['harmony']);self.assertEqual(value,before)
        self.assertEqual(prepared['source'],value['project']['tracks'][0]['notes'])
    def test_one_clicked_note_and_long_phrase_validation(self):
        value=request();value['project']['tracks'][0]['notes']=[dict(pitch=60,start_beat=0,duration_beats=.5,velocity=80)]
        self.assertEqual(prepare_melody_arrangement(value)['end'],4)
        value['project']['tracks'][0]['notes'].append(dict(pitch=65,start_beat=64,duration_beats=1,velocity=80))
        with self.assertRaises(ValueError):prepare_melody_arrangement(value)
        value['project']['tracks'][0]['notes'].pop();value['project']['tracks'][0]['instrument']='drums'
        with self.assertRaises(ValueError):prepare_melody_arrangement(value)
    def test_router_passes_live_melody_to_multitrack_backend(self):
        calls=[]
        class Backend:
            info={}
            def generate(self,value):calls.append(value);return {'mode':'actual-request'}
        engines=StudioEngines(Backend(),Backend());value=request();value['task']='arrange_melody'
        self.assertEqual(engines.generate(value),{'mode':'actual-request'});self.assertIs(calls[0],value)
        self.assertTrue(engines.info['melody_arranger'])
    def test_five_real_decoded_parts_and_monophonic_bass_without_demo_notes(self):
        import torch
        import threading
        from training.vendor.skytnt.midi_tokenizer import MIDITokenizerV2
        from training.multitrack_backend import MultitrackEngine
        tok=MIDITokenizerV2()
        class Protocol:
            def forward(self,x,cache):return torch.zeros((1,1,1))
            def forward_token(self,hidden,x,cache):return -2*torch.arange(tok.vocab_size,dtype=torch.float32).reshape(1,1,-1)
        engine=object.__new__(MultitrackEngine);engine.device=torch.device('cpu');engine.tokenizer=tok
        engine.model=Protocol();engine.lock=threading.Lock();engine.info={'model':'protocol-only'}
        value=request();value['task']='arrange_melody';value['project']['tracks'][0]['notes']=[dict(pitch=73,start_beat=0,duration_beats=4,velocity=80)]
        before=copy.deepcopy(value)
        with patch('training.ensemble_preview.make_prompt',side_effect=AssertionError('A prompt must never replace live melody')):
            result=engine.generate(value)
        self.assertEqual(value,before);self.assertEqual(result['arrangement_mode'],'selected_melody_full_band')
        self.assertEqual([t['instrument'] for t in result['tracks']],INSTRUMENTS);self.assertFalse(result['harmony_guidance'])
        previous=0
        for note in result['tracks'][1]['notes']:
            self.assertGreaterEqual(note['start_beat']+1e-6,previous)
            previous=note['start_beat']+note['duration_beats']

if __name__=='__main__':unittest.main()
