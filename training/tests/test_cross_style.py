import copy,importlib.util
from pathlib import Path
import unittest
import torch
from training.cross_style_data import title_key,fingerprint,make_rows,cap,assign_new
from training.temporal_note_model import dataset
spec=importlib.util.spec_from_file_location('cross_train',Path(__file__).resolve().parents[2]/'scripts/train-cross-style.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class CrossStyleTests(unittest.TestCase):
    def test_title_and_transposition_alias_guards(self):
        self.assertEqual(title_key('Ａ Song!'),title_key('a song'))
        a=[dict(pitch=60+i,start_beat=i,duration_beats=.5) for i in range(4)]
        b=[dict(pitch=n['pitch']+5,start_beat=n['start_beat']+2,duration_beats=n['duration_beats']) for n in a]
        self.assertEqual(fingerprint(a),fingerprint(b))
    def test_long_chord_blockers_cannot_leave_fake_top_line(self):
        notes=[dict(pitch=p,start_beat=t,duration_beats=d,velocity=80) for p,t,d in [(60,0,8),(64,0,1),(67,2,1),(69,8,1),(71,9,1)]]
        rows,_=make_rows(notes,lambda t:[14,round(t*24)%96],[],'w')
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['previous_pitch'],69)
    def test_style_metadata_not_in_inputs(self):
        notes=[dict(pitch=60+i,start_beat=i,duration_beats=.5,velocity=80) for i in range(5)]
        a,_=make_rows(notes,lambda t:[14,round(t*24)%96],[],'w');b=copy.deepcopy(a)
        for r in a:r['style']='classical'
        for r in b:r['style']='pop_song'
        x,*_=dataset(a,64);xx,*_=dataset(b,64);self.assertTrue(x.equal(xx))
    def test_caps_and_fixed_group_partitions(self):
        self.assertEqual(cap(list(range(10)),4),[0,3,6,9])
        rows=assign_new([dict(composition_id=str(i)) for i in range(50)])
        from collections import Counter
        self.assertEqual(dict(Counter(r['split'] for r in rows)),{'test':20,'validation':10,'train':20})
    def test_training_style_batches_balanced_and_unknown_style_rejected(self):
        rows=[{'style':s} for s in m.STYLES for _ in range(4)];pools=m.style_pools(rows)
        indices=m.style_batch(pools,32,torch.Generator().manual_seed(42))
        from collections import Counter
        self.assertEqual(set(Counter(rows[i]['style'] for i in indices.tolist()).values()),{32})
        with self.assertRaises(ValueError):m.style_pools([{'style':'classical'}])
        with self.assertRaises(ValueError):m.style_pools(rows+[{'style':'unverified_rnb'}])
