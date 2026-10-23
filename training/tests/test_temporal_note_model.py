import copy
import unittest
import torch
from training.temporal_note_model import TemporalNoteModel,features,dataset
from training.single_note_training import samples

class TemporalNoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_long_window_trim_uses_past_not_target_duration(self):
        notes=[dict(pitch=60+i%5,start_beat=i,duration_beats=.5,velocity=80) for i in range(50)]
        a=list(samples(notes,'w',context_notes=64,trim_context=True))[-1]
        notes[-1]['duration_beats']=3
        b=list(samples(notes,'w',context_notes=64,trim_context=True))[-1]
        self.assertEqual(a['source_context_onsets'],b['source_context_onsets'])
        self.assertGreater(a['context_notes'],16)
        for r in (a,b):r['observed_timing']=[[14,round(t*24)%96] for t in r['source_context_onsets']]
        xa,*_=dataset([a],64);xb,*_=dataset([b],64)
        self.assertTrue(xa.equal(xb))
    def test_padded_future_features_do_not_affect_state(self):
        model=TemporalNoteModel().eval()
        x=torch.tensor([features([(0,0,60,12,80)],[[14,0]])])
        changed=x.clone();changed[:,1:,0]=100;changed[:,1:,5]=64;changed[:,1:,6]=767
        with torch.inference_mode():a=model(x);b=model(changed)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)))
    def test_beat_ablation_and_zero_initialized_adapter(self):
        model=TemporalNoteModel().eval()
        x=torch.tensor([features([(0,0,60,12,80),(12,0,64,12,80)],[[14,0],[14,12]])])
        changed=x.clone();changed[:,:2,6]=24
        with torch.inference_mode():a=model(x);b=model(changed)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)))
        with torch.no_grad():model.timing_projection.weight.normal_(0,.1)
        with torch.inference_mode():a=model(x);b=model(changed)
        self.assertFalse(a[0].equal(b[0]))
        model.use_beat=False
        with torch.inference_mode():a=model(x);b=model(changed)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)))
    def test_history_is_longer_than_sixteen(self):
        notes=[(i*6,0,60+i%5,6,80) for i in range(40)]
        x=features(notes,[[14,i*6%96] for i in range(40)],64)
        self.assertEqual(sum(row[2]>0 for row in x),40)
        self.assertEqual(sum(row[2]>0 for row in features(notes,[[14,0]]*40,16)),16)
        with self.assertRaises(ValueError):features(notes,[],64)
