"""Verify matched draws, final states, source fit and raw native continuations."""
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
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-balanced-exits-v333.py')
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
from training.studio_task_learning import flags
pattern_spec=importlib.util.spec_from_file_location('patterns',ROOT/'scripts/audit-relative-patterns-v330.py')
patterns=importlib.util.module_from_spec(pattern_spec);pattern_spec.loader.exec_module(patterns)
def pattern_summary(data):
    out={}
    for policy,rows in data.items():
        metrics=[patterns.measure([p['on']['pitch'] for p in r['pairs']]) for r in rows]
        out[policy]=dict(n=len(rows),equal_interval_7plus=sum(r['nonzero_equal_interval_7plus'] for r in metrics),direction_8plus=sum(r['strict_direction_8plus'] for r in metrics),primitive_period3=sum(bool(r['primitive_pitch_motif_three_repetitions']['3']) for r in metrics),primitive_period4=sum(bool(r['primitive_pitch_motif_three_repetitions']['4']) for r in metrics))
    return out

def main():
    records,vocab,tensors,_=t.t.setup();p=json.loads((t.R/'balanced-exits-v333-protocol.json').read_text())
    for filename,key in [('scripts/train-balanced-exits-v333.py','implementation_sha256'),('training/relative_note_model_v329.py','model_sha256'),('training/macro_note_model_v324.py','base_model_sha256'),('training/research-archives/macro-notes-v323/rows.json.gz','dataset_sha256'),('training/research-archives/macro-notes-v323/train-vocabulary.json','vocabulary_sha256')]:assert t.t.role.sha(ROOT/filename)==p[key]
    dp=t.R/'balanced-exits-v333-draws.json';assert t.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text())
    for batches in draws.values():
        assert len(batches)==1000
        for pair in batches:
            a,b=pair['uniform'],pair['balanced'];assert len(a)==len(b)==72 and a[:48]==b[:48]
            for ids in (a,b):assert all(records[i]['metadata']['split']=='train' for i in ids)
            for domain in ('old','new'):
                for length in (1,2,3,4,8,16):assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['requested_length']==length for i in a[:48])==4
                assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['requested_length']==16 for i in a[48:])==12
                for kind in ('repeat_exit','repeat_continue'):assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['requested_length']==16 and records[i]['metadata']['source_fullhistory_kind']==kind for i in b[48:])==6
    index=json.loads((t.R/'balanced-exits-v333-training.json').read_text());base=json.loads((t.R/'relative-readout-v329-protocol.json').read_text());nativep=json.loads((t.R/'macro-native-v325-protocol.json').read_text());cases={c['name']:c for c in nativep['cases']}
    allpairs=replayed=0;results=[];reports=[];pattern_comparisons=[]
    for item in index['results']:
        r=json.loads((t.R/item['report']).read_text());reports.append(r)
        assert r['all_updates_replayed_exactly'] and r['protocol_sha256']==t.t.role.sha(t.R/'balanced-exits-v333-protocol.json')
        parentp=t.R/f"relative-readout-v329-relative-{r['seed']}.json";assert t.t.role.sha(parentp)==p['initial_reports'][str(r['seed'])];parent=json.loads(parentp.read_text())
        parentarchive=t.t.ARCHIVE/parent['archive'];assert t.t.role.sha(parentarchive)==p['initial_archives'][str(r['seed'])]
        with tarfile.open(parentarchive) as tar:initial=load(tar.extractfile('model.safetensors').read())
        model=t.t.make(vocab,'relative',base['parents'][str(r['seed'])]);model.load_state_dict(initial,strict=True);model.eval()
        assert t.cohort_scores(model,records,tensors,'train')==r['baseline_train']
        assert t.t.source_score(model,records,tensors)==parent['after_source']
        archive=t.A/r['archive'];assert t.t.role.sha(archive)==r['archive_sha256']
        with tarfile.open(archive) as tar:wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
        state=torch.load(io.BytesIO(ob),weights_only=True,map_location='cpu');assert state['step']==1000 and state['losses']==r['losses']
        model.load_state_dict(load(wb),strict=True);model.eval()
        assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
        assert t.cohort_scores(model,records,tensors,'train')==r['train']
        assert t.t.source_score(model,records,tensors)==r['development']
        path=t.A/r['native']['archive'];assert t.t.role.sha(path)==r['native']['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summaries=[]
        for policy,rows in data.items():
            names=set(cases) if policy=='sample' else set(nativep['greedy_unique_case_names']);assert len(rows)==len(names) and {x['name'] for x in rows}==names
            for x in rows:
                assert len(x['pairs'])==24 and x['flags']==flags([n['on']['pitch'] for n in x['pairs']])
                for pair in x['pairs']:
                    on,off=pair['on'],pair['off'];assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and 0<=on['pitch']<128
                    assert 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0;allpairs+=1
            for suite in ('primary80','short30'):
                subset=[x for x in rows if x['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(subset),flags={k:sum(x['flags'][k] for x in subset) for k in ('same4','same8','alternating8')}))
            torch.set_num_threads(1)
            for i in (0,len(rows)//2,len(rows)-1):
                x=rows[i];assert t.t.generate(model,cases[x['name']],vocab,policy)==x;replayed+=24
        assert summaries==r['native']['summaries']
        parent_native=t.t.ARCHIVE/parent['after_native']['archive'];assert t.t.role.sha(parent_native)==parent['after_native']['sha256']
        pattern_comparisons.append(dict(label=r['label'],parent=pattern_summary(json.loads(gzip.decompress(parent_native.read_bytes()))),after=pattern_summary(data)))
        failures=list(t.t.gates(r['development'],r['native'],parent['after_source'],parent['after_native'])['failures'])
        for d in ('old','new'):
            a=r['train'][d]
            if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:failures.append(d+'/TRAIN_exit_below70pct')
            if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:failures.append(d+'/TRAIN_continue_below90pct')
            if a['background']['correct']<r['baseline_train'][d]['background']['correct']:failures.append(d+'/TRAIN_background')
        assert failures==r['failures'] and (not failures)==r['passes_all'];results.append(dict(label=r['label'],archive_and_metrics_verified=True))
    assert allpairs==15840 and replayed==576
    comparisons=[]
    for seed in (17,29):
        a=next(r for r in reports if r['seed']==seed and r['arm']=='uniform');b=next(r for r in reports if r['seed']==seed and r['arm']=='balanced')
        comparisons.append(dict(seed=seed,balanced_vs_uniform=t.t.gates(b['development'],b['native'],a['development'],a['native'])))
    assert comparisons==index['comparisons']
    t.t.role.write(t.R/'balanced-exits-v333-verification.json',dict(complete=True,all_TRAIN_draws_and_balances_checked=True,all_source_and_fit_gates_recomputed=True,
        candidate_updates=4000,training_program_exact_replay_updates=4000,full_state_archives_verified=4,
        exploratory_pattern_comparisons=pattern_comparisons,pattern_implementation_sha256=t.t.role.sha(ROOT/'scripts/audit-relative-patterns-v330.py'),pattern_scope='Post-trial descriptive diagnostics, not preregistered aesthetic gates.',native_pairs_structurally_checked=allpairs,
        selected_native_pairs_regenerated_exact=replayed,other_pairs_not_independently_regenerated=True,results=results,installed=False,musicality_verified=False))
    print('VERIFIED',allpairs,replayed,flush=True)

if __name__=='__main__':main()
