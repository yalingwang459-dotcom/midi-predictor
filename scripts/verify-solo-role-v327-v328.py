"""Independent source/selection/native checks for the matched solo role experiment."""
import gzip
import hashlib
import importlib.util
import io
import json
import math
import sys
import tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('experiment',ROOT/'scripts/train-solo-role-v327-v328.py')
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
from training.studio_task_learning import flags
from training.macro_note_model_v324 import note_arrays

def main():
    proto=json.loads((t.REPORT/'solo-role-v328-protocol.json').read_text())
    assert t.sha(ROOT/'scripts/train-solo-role-v327-v328.py')==proto['implementation_sha256']
    assert t.sha(ROOT/'training/macro_note_model_v324.py')==proto['model_sha256']
    assert t.sha(ROOT/'scripts/evaluate-macro-native-v325.py')==proto['native_implementation_sha256']
    admission=json.loads((t.REPORT/'solo-role-v327-protocol.json').read_text())
    assert t.sha(t.REPORT/'solo-role-v327-protocol.json')==proto['source_admission_sha256']
    rows_path=t.ARCHIVE/'solo-rows.json.gz'
    assert t.sha(rows_path)==admission['dataset_sha256']
    rows=json.loads(gzip.decompress(rows_path.read_bytes()))
    sources=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-clarinet-v250/candidates.json.gz').read_bytes()))
    lines={x['line']:x for x in sources}
    expected_keys=set()
    for line in sources:
        for i in range(1,len(line['notes'])):
            for length in t.LENGTHS:expected_keys.add((line['line'],i,length))
    observed=set();note_checks=0
    for r in rows:
        line=lines[r['piece']];i=r['target_index'];length=r['requested_length']
        key=(r['piece'],i,length);assert key not in observed;observed.add(key)
        assert r['split']=='train' and r['work_group']==line['group']
        expected=[]
        for j in range(max(0,i-length),i+1):
            n=line['notes'][j]
            # Successor annotations independently specify exact rational duration and gap.
            if j:
                duration=line['targets'][j-1]['duration_quarters'];wait=line['targets'][j-1]['silence_quarters']
            else:
                q=Q(str(n['duration_beats'])).limit_denominator(15360)
                assert abs(float(q)-n['duration_beats'])<1e-9
                duration=str(q);wait='0'
            expected.append(dict(pitch=n['pitch'],velocity=n['velocity'],duration_quarters=duration,wait_quarters=wait))
        assert r['input']==expected[:-1] and r['target']==expected[-1]
        assert r['interval']==expected[-1]['pitch']-expected[-2]['pitch']
        p,inter,num,l=note_arrays(r['input'])
        assert l==len(expected)-1
        for j,n in enumerate(expected[:-1]):
            assert int(p[j])==n['pitch']
            assert int(inter[j])==(255 if j==0 else n['pitch']-expected[j-1]['pitch']+127)
            exact=torch.tensor([math.log1p(float(Q(n['duration_quarters']))),math.log1p(0. if j==0 else float(Q(n['wait_quarters']))),n['velocity']/127])
            assert torch.equal(num[j],exact);note_checks+=1
    assert observed==expected_keys and len(rows)==21408
    records,vocab,tensors,lookup=t.train.setup()
    assert not {r['work_group'] for r in rows}&{r['metadata']['work_group'] for r in records}
    dp=t.REPORT/'solo-role-v328-draws.json';assert t.sha(dp)==proto['draws_sha256']
    draws=json.loads(dp.read_text())
    for batches in draws.values():
        assert len(batches)==200
        for b in batches:
            assert b['control'][:48]==b['solo'][:48]
            for arm in ('control','solo'):
                assert len(b[arm])==72
                for idx in b[arm]:
                    if idx<len(records):assert records[idx]['metadata']['split']=='train'
                    else:assert arm=='solo' and rows[idx-len(records)]['split']=='train'
            for domain in ('old','new'):
                for length in t.LENGTHS:
                    assert sum(records[idx]['metadata']['domain']==domain and records[idx]['metadata']['requested_length']==length for idx in b['control'])==6
            for length in t.LENGTHS:
                assert sum(rows[idx-len(records)]['requested_length']==length for idx in b['solo'][48:])==4
    report=json.loads((t.REPORT/'solo-role-v328-training.json').read_text())
    cases=json.loads((t.REPORT/'macro-native-v325-protocol.json').read_text())['cases'];case_by_name={c['name']:c for c in cases}
    pair_count=regenerated=0
    solo_fit=[]
    fit_rows=[r for r in rows if r['requested_length']==16]
    fit_arrays=[note_arrays(r['input']) for r in fit_rows]
    def fit_score(model):
        model.eval();correct=0;nll=0.
        with torch.inference_mode():
            for start in range(0,len(fit_rows),256):
                aa=fit_arrays[start:start+256]
                h=model.encode(torch.stack([a[0] for a in aa]),torch.stack([a[1] for a in aa]),torch.stack([a[2] for a in aa]),torch.tensor([a[3] for a in aa]))
                y=torch.tensor([r['target']['pitch'] for r in fit_rows[start:start+256]])
                logits=model.pitch(h);correct+=int((logits.argmax(-1)==y).sum())
                nll+=float(torch.nn.functional.cross_entropy(logits,y,reduction='sum'))
        return dict(n=len(fit_rows),correct=correct,pitch_nll=nll/len(fit_rows),scope='TRAIN fit only; not held-out solo quality')
    for run in report['results']:
        archive=t.ARCHIVE/(run['label']+'-model-and-optimizer.tar.gz')
        assert t.sha(archive)==run['archive_sha256'] and run['all_updates_replayed_exactly']
        with tarfile.open(archive) as tar:
            wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(wb).hexdigest()==run['weights_sha256'] and hashlib.sha256(ob).hexdigest()==run['optimizer_sha256']
        cp=proto['parents'][str(run['seed'])]
        model=t.new_model(vocab,cp);initial={k:v.clone() for k,v in model.state_dict().items()};parent_fit=fit_score(model);model.load_state_dict(load(wb),strict=True);model.eval();solo_fit.append(dict(label=run['label'],parent=parent_fit,after=fit_score(model)))
        for name,parameter in model.named_parameters():
            if not parameter.requires_grad:assert torch.equal(parameter,initial[name])
        optimizer=torch.load(io.BytesIO(ob),weights_only=True,map_location='cpu')
        assert optimizer['step']==200 and optimizer['losses']==run['losses']
        for mode in ('sample','greedy'):
            assert len(run[mode])==(110 if mode=='sample' else 55)
            for trajectory in run[mode]:
                pairs=trajectory['pairs'];assert len(pairs)==24
                assert trajectory['flags']==flags([p['on']['pitch'] for p in pairs])
                for pair in pairs:
                    on,off=pair['on'],pair['off']
                    assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and 0<=on['pitch']<128
                    assert 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0
                    pair_count+=1
            selected=[run[mode][i] for i in (0,len(run[mode])//2,len(run[mode])-1)]
            torch.set_num_threads(1)
            for trajectory in selected:
                assert t.native.generate(model,case_by_name[trajectory['name']],vocab,mode)==trajectory
                regenerated+=24
        # Source metrics were produced with four threads; match that reduction order.
        torch.set_num_threads(4)
        assert t.train.evaluate(model,records,tensors)==run['development']
    assert pair_count==15840 and regenerated==576
    out=dict(complete=True,solo_TRAIN_fit=solo_fit,source_views_verified=len(rows),observed_note_features_verified=note_checks,exact_source_target_checks=len(rows),
        all_train_only_draws_checked=True,collection_disjoint_from_previous_groups=True,actual_candidate_updates=800,
        training_program_exact_replay_updates=800,archived_full_states_verified=4,frozen_temporal_parameters_verified=True,
        native_pairs_structurally_checked=pair_count,selected_native_pairs_regenerated_exact=regenerated,
        other_native_pairs_not_independently_regenerated=True,development_metrics_recomputed=True,installed=False,musicality_verified=False)
    t.write(t.REPORT/'solo-role-v327-v328-verification.json',out);print(out)

if __name__=='__main__':main()
