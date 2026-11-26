"""Independent support, label, archive, baseline and selected native replay checks."""
import gzip
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-relative-readout-v329.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.relative_note_model_v329 import logits
from training.studio_task_learning import flags

def main():
    records,vocab,tensors,_=t.setup()
    p=json.loads((t.REPORT/'relative-readout-v329-protocol.json').read_text())
    assert t.role.sha(ROOT/'scripts/train-relative-readout-v329.py')==p['implementation_sha256']
    for filename,key in [('training/relative_note_model_v329.py','model_sha256'),('training/macro_note_model_v324.py','base_model_sha256'),('training/research-archives/macro-notes-v323/rows.json.gz','dataset_sha256'),('training/research-archives/macro-notes-v323/train-vocabulary.json','vocabulary_sha256')]:
        assert t.role.sha(ROOT/filename)==p[key]
    draw_path=t.REPORT/'relative-readout-v329-draws.json';assert t.role.sha(draw_path)==p['draws_sha256']
    draws=json.loads(draw_path.read_text())
    original=json.loads((t.REPORT/'macro-model-v324-draws.json').read_text())
    for seed,batches in draws.items():
        assert batches==original[seed][:500] and len(batches)==500
        for batch in batches:
            assert len(batch)==72 and all(records[i]['metadata']['split']=='train' for i in batch)
            for domain in ('old','new'):
                for length in (1,2,3,4,8,16):
                    assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['requested_length']==length for i in batch)==6
    # Independently verify target-to-interval mapping across every archived view.
    for i,r in enumerate(records):
        last=r['input']['notes'][-1]['pitch'];target=r['target']['pitch']
        assert int(tensors['y'][i,0])==target
        assert int(tensors['y'][i,3])==target-last+127
    result=json.loads((t.REPORT/'relative-readout-v329-training.json').read_text())
    native_spec=json.loads((t.REPORT/'macro-native-v325-protocol.json').read_text())
    assert t.role.sha(t.REPORT/'macro-native-v325-protocol.json')==p['native_protocol_sha256']
    cases={c['name']:c for c in native_spec['cases']}
    old=json.loads((t.REPORT/'macro-native-v325-evaluation.json').read_text())['results']
    total=regenerated=baseline_identical=0;checks=[]
    for item in result['results']:
        report=json.loads((t.REPORT/item['report']).read_text())
        assert report['protocol_sha256']==t.role.sha(t.REPORT/'relative-readout-v329-protocol.json')
        archive=t.ARCHIVE/report['archive'];assert t.role.sha(archive)==report['archive_sha256']
        with tarfile.open(archive) as tar:
            weights=tar.extractfile('model.safetensors').read();optimizer=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(weights).hexdigest()==report['weights_sha256']
        assert hashlib.sha256(optimizer).hexdigest()==report['optimizer_sha256']
        state=torch.load(io.BytesIO(optimizer),weights_only=True,map_location='cpu')
        assert state['step']==500 and state['losses']==report['losses'] and report['all_updates_replayed_exactly']
        model=t.make(vocab,report['mode'],p['parents'][str(report['seed'])]);before_weights={k:v.clone() for k,v in model.state_dict().items()}
        for phase in ('before','after'):
            if phase=='after':model.load_state_dict(load(weights),strict=True)
            model.eval()
            # Same-note interval0 is always included, including pitch0 and127.
            with torch.inference_mode():
                h=torch.randn(128,128,generator=torch.Generator().manual_seed(329))
                last=torch.arange(128)
                lp=model.pitch_logits(h,last)
                if report['mode']=='relative':
                    raw=model.interval(h)
                    expected=torch.stack([raw[last_pitch,torch.arange(128)-last_pitch+127] for last_pitch in range(128)])
                    assert torch.equal(lp,expected)
                    assert torch.equal(lp[torch.arange(128),last],raw[:,127])
                    assert torch.isfinite(lp).all() and torch.isfinite(lp.log_softmax(-1)).all()
                else:assert torch.equal(lp,model.pitch(h))
                ids=draws[str(report['seed'])][0][:12]
                hidden,pitch_logits=logits(model,tensors,ids)
                y=tensors['y'][ids]
                a=model.heads(hidden,y[:,0],y[:,1])[0]
                b=model.heads(hidden,(y[:,0]+17)%128,(y[:,1]+1)%len(vocab['duration_quarters']))[0]
                assert torch.equal(a,b)
                # Relative readout uses past-only hidden/last pitch, not gold labels.
                assert torch.equal(pitch_logits,model.pitch_logits(hidden,tensors['pitch'][ids, tensors['lengths'][ids]-1]))
            source=t.source_score(model,records,tensors);assert source==report[phase+'_source']
            native_info=report[phase+'_native'];path=t.ARCHIVE/native_info['archive'];assert t.role.sha(path)==native_info['sha256']
            trajectories=json.loads(gzip.decompress(path.read_bytes()));computed=[]
            for policy in ('sample','greedy'):
                data=trajectories[policy]
                expected_names=set(cases) if policy=='sample' else set(native_spec['greedy_unique_case_names'])
                assert {r['name'] for r in data}==expected_names and len(data)==len(expected_names)
                for r in data:
                    assert len(r['pairs'])==24 and r['flags']==flags([x['on']['pitch'] for x in r['pairs']])
                    for pair in r['pairs']:
                        on,off=pair['on'],pair['off']
                        assert on['pitch']==off['pitch'] and 0<=on['pitch']<128
                        assert on['inst']==off['inst']==1 and 0<on['vel']<=127 and off['vel']==0
                        assert on['time']>=0 and off['time']>0
                        total+=1
                for suite in ('primary80','short30'):
                    rows=[r for r in data if r['suite']==suite]
                    computed.append(dict(policy=policy,suite=suite,n=len(rows),flags={key:sum(r['flags'][key] for r in rows) for key in ('same4','same8','alternating8')}))
                torch.set_num_threads(1)
                for idx in (0,len(data)//2,len(data)-1):
                    r=data[idx];assert t.generate(model,cases[r['name']],vocab,policy)==r;regenerated+=24
                if phase=='before' and report['mode']=='absolute':
                    prior=next(r for r in old if r['seed']==report['seed'])
                    assert data==prior[policy];baseline_identical+=len(data)*24
            assert computed==native_info['summaries']
        if report['mode']=='relative':
            # Unused absolute readout has no optimizer state/weight decay updates.
            assert torch.equal(model.pitch.weight,before_weights['pitch.weight'])
            assert torch.equal(model.pitch.bias,before_weights['pitch.bias'])
        checks.append(dict(label=report['label'],source_metrics_recomputed=True,support_checked=True,archive_verified=True))
    assert total==31680 and regenerated==1152 and baseline_identical==7920
    comparisons=[]
    reports=[json.loads((t.REPORT/i['report']).read_text()) for i in result['results']]
    for seed in (17,29):
        a=next(r for r in reports if r['seed']==seed and r['mode']=='absolute');r=next(r for r in reports if r['seed']==seed and r['mode']=='relative')
        comparisons.append(dict(seed=seed,absolute_vs_parent=t.gates(a['after_source'],a['after_native'],a['before_source'],a['before_native']),
            relative_initial_vs_parent=t.gates(r['before_source'],r['before_native'],a['before_source'],a['before_native']),
            relative_vs_parent=t.gates(r['after_source'],r['after_native'],a['before_source'],a['before_native']),
            relative_vs_matched_control=t.gates(r['after_source'],r['after_native'],a['after_source'],a['after_native'])))
    assert comparisons==result['comparisons']
    out=dict(complete=True,all_source_interval_labels_checked=len(records),all_draws_TRAIN_only=True,
        candidate_updates=2000,training_program_exact_replay_updates=2000,full_archives_verified=4,
        support_all128_last_pitches_and_all128_next_pitches_checked=True,same_note_always_available=True,
        all_source_metrics_and_gates_recomputed=True,native_pairs_structurally_checked=total,
        selected_pairs_independently_regenerated=regenerated,other_pairs_not_independently_regenerated=True,
        absolute_initial_pairs_identical_to_v325=baseline_identical,checks=checks,installed=False,musicality_verified=False)
    t.role.write(t.REPORT/'relative-readout-v329-verification.json',out);print(out)

if __name__=='__main__':main()
