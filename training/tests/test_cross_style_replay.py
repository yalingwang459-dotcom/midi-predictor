import copy,hashlib,importlib.util,json,tempfile
from pathlib import Path
import unittest
from music21 import stream,meter,note
from training.cross_style_replay import prepare
spec=importlib.util.spec_from_file_location('continue_cross',Path(__file__).resolve().parents[2]/'scripts/continue-cross-style.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class CrossStyleReplayTests(unittest.TestCase):
    def anchor(self):return dict(macro_style_pitch_nll=2.,by_domain={d:dict(pitch_nll=2.) for d in m.DOMAINS})
    def test_better_average_cannot_hide_classical_regression(self):
        anchor=self.anchor();candidate=copy.deepcopy(anchor);candidate['macro_style_pitch_nll']=1.8
        candidate['by_domain']['classical_quartet']['pitch_nll']=2.1
        passed,failed=m.checkpoint_gate(candidate,anchor,2.)
        self.assertFalse(passed);self.assertEqual(failed,['classical_quartet'])
    def test_unchanged_epoch_zero_remains_best_without_improvement(self):
        anchor=self.anchor();self.assertFalse(m.checkpoint_gate(anchor,anchor,2.)[0])
        candidate=copy.deepcopy(anchor);candidate['macro_style_pitch_nll']=1.9
        self.assertTrue(m.checkpoint_gate(candidate,anchor,2.)[0])
    def test_replay_never_reads_original_test_and_preserves_frozen_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent';parent.mkdir();source=root/'quartets';source.mkdir();files={}
            for split in ('train','validation','test'):
                p=parent/(split+'.jsonl');p.write_bytes(('{ "song_id":"pop:'+split+'", "style":"pop_song", "composition_id":"pop:'+split+'" }\n').encode())
                files[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            (parent/'manifest.json').write_text(json.dumps(dict(files=files,works=[])))
            score=stream.Score()
            for _ in range(4):
                part=stream.Part();bar=stream.Measure(number=1);bar.append(meter.TimeSignature('4/4'));bar.append(note.Note('C4',quarterLength=1));bar.append(note.Note('E4',quarterLength=1));part.append(bar);score.append(part)
            path=source/'source.xml';score.write('musicxml',fp=str(path));sha=hashlib.sha256(path.read_bytes()).hexdigest()
            entries=[dict(work_id=w,file='source.xml',id=str(i),sha256=sha) for i,w in enumerate(('training','validation'))]
            entries.append(dict(work_id='held-out',file='DOES-NOT-EXIST.xml'))
            (source/'converted.json').write_text(json.dumps(dict(commit='pinned',license='CC0-1.0',scores=entries)))
            split_path=root/'split.json';split_path.write_text(json.dumps(dict(commit='pinned',works={'training':'train','validation':'validation','held-out':'test'})))
            out=root/'out';result=prepare(parent,source,split_path,out)
            self.assertEqual((out/'test.jsonl').read_bytes(),(parent/'test.jsonl').read_bytes())
            self.assertEqual([r['split'] for r in result['replay_sources']],['train','validation'])
            # Even a checksum-valid parent cannot silently put one composition in train and test.
            changed=json.loads((parent/'test.jsonl').read_text());changed['composition_id']='pop:train'
            (parent/'test.jsonl').write_text(json.dumps(changed)+'\n')
            files['test.jsonl']=hashlib.sha256((parent/'test.jsonl').read_bytes()).hexdigest()
            (parent/'manifest.json').write_text(json.dumps(dict(files=files,works=[])))
            with self.assertRaisesRegex(ValueError,'Composition crosses'):
                prepare(parent,source,split_path,root/'invalid-out')
