import copy
import threading
import unittest
from types import SimpleNamespace
from training.ensemble_preview import make_prompt,continue_ensemble
from training.desktop_service import validate_project_request

class EnsemblePreviewTests(unittest.TestCase):
    def test_authored_prompt_is_valid_and_disclosed_as_four_bars(self):
        prompt=make_prompt();validate_project_request(dict(project=prompt,selected_track_id='keys'))
        self.assertEqual(prompt['bars'],4);self.assertEqual(len(prompt['tracks']),5)
        self.assertFalse(prompt['harmony_guidance'])
        for t in prompt['tracks']:
            self.assertTrue(t['notes']);self.assertTrue(all(n['start_beat']+n['duration_beats']<=16 for n in t['notes']))
    def test_all_prompt_tracks_preserved_in_one_continuous_model_cache(self):
        import torch
        from training.vendor.skytnt.midi_tokenizer import MIDITokenizerV2
        tok=MIDITokenizerV2()
        class Protocol:
            count=0
            event_caches=[]
            def forward(self,x,cache):
                self.count+=1;self.event_caches.append(id(cache))
                self.name_index=0
                return torch.zeros((1,1,1))
            def forward_token(self,hidden,x,cache):
                name=['event',*tok.events['note']][self.name_index];self.name_index+=1
                logits=torch.full((1,1,tok.vocab_size),-20.)
                part=(self.count-1)%5+1
                value={'time1':1,'time2':0,'track':part,'channel':9 if part==3 else part-1,
                       'pitch':36 if part in (2,3) else 60,'velocity':75,'duration':4}.get(name)
                token=(tok.eos_id if self.count>=6 else tok.event_ids['note']) if name=='event' else tok.parameter_ids[name][value]
                logits[0,0,token]=20
                return logits
        model=Protocol();engine=SimpleNamespace(model=model,tokenizer=tok,device=torch.device('cpu'),info={'model':'protocol-only'})
        prompt=make_prompt();before=copy.deepcopy(prompt)
        song,report=continue_ensemble(engine,prompt,bars=6,seed=47)
        self.assertEqual(prompt,before);self.assertEqual(len(set(model.event_caches)),1)
        self.assertFalse(report['reference_audio_used_as_model_input'])
        for source,track in zip(prompt['tracks'],song['tracks']):
            self.assertEqual(source['notes'],track['notes'][:len(source['notes'])])
            self.assertTrue(all(16<=n['start_beat']<24 and n['start_beat']+n['duration_beats']<=24 for n in track['notes'][len(source['notes']):]))
        self.assertTrue(all(report['generated_notes'].values()))
    def test_invalid_length_is_rejected_before_model_sampling(self):
        engine=SimpleNamespace()
        for bars in (4,17,True):
            with self.assertRaises(ValueError):continue_ensemble(engine,make_prompt(),bars=bars)

if __name__=='__main__':unittest.main()
