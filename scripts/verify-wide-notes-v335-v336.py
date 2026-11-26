"""Independent feature-conflict reconstruction and width-trial artifact checks."""
import collections
import gzip
import hashlib
import importlib.util
import io
import json
import math
import sys
import tarfile
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-wide-notes-v336.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
ps=importlib.util.spec_from_file_location('patterns',ROOT/'scripts/audit-relative-patterns-v330.py');patterns=importlib.util.module_from_spec(ps);ps.loader.exec_module(patterns)
from training.studio_task_learning import flags

def source_audit(records):
    report=json.loads((t.R/'input-identifiability-v335-audit.json').read_text());groups=collections.defaultdict(list)
    for i,r in enumerate(records):
        if r['metadata']['split']!='train' or r['metadata']['requested_length']!=16:continue
        notes=r['input']['notes'];pitches=[n['pitch'] for n in notes];interval=[255]+[b-a+127 for a,b in zip(pitches,pitches[1:])]
        numeric=torch.tensor([[math.log1p(float(Fraction(n['duration_quarters']))),math.log1p(0. if j==0 else float(Fraction(n['wait_quarters']))),n['velocity']/127] for j,n in enumerate(notes)],dtype=torch.float32)
        # Independent reconstruction from source fields, not cached trainer tensors.
        key=(len(notes),tuple(pitches),tuple(interval),tuple(tuple(x) for x in numeric.tolist()))
        groups[key].append(i)
    ceiling=0;conflict_ids=[];scores={d:{k:dict(n=0,correct=0) for k in ('background','repeat_continue','repeat_exit')} for d in ('old','new')};same=kept=0
    for key,ids in groups.items():
        counts=collections.Counter(records[i]['target']['pitch'] for i in ids);ceiling+=max(counts.values());last=key[1][-1]
        exits=collections.Counter(records[i]['target']['pitch'] for i in ids if records[i]['metadata']['source_fullhistory_kind']=='repeat_exit')
        choice=last if last in counts else min(exits or counts,key=lambda pitch:(-(exits or counts)[pitch],pitch))
        if len(counts)>1:conflict_ids.append(tuple(ids))
        for i in ids:
            r=records[i];s=scores[r['metadata']['domain']][r['metadata']['source_fullhistory_kind']];s['n']+=1;s['correct']+=int(choice==r['target']['pitch'])
            if r['target']['pitch']==last:same+=1;kept+=int(choice==last)
    assert len(groups)==report['exact_input_groups']==7386 and ceiling==report['deterministic_TRAIN_top1_ceiling']==9271
    assert set(conflict_ids)=={tuple(x['ids']) for x in report['conflicts']}
    assert scores==report['diagnostic_repeat_preserving_choice_scores'] and same==kept==1161
    return dict(exact_input_groups=len(groups),conflicts=len(conflict_ids),ceiling=ceiling,all_same_pitch_targets_preserved=same,compatibility_choice_scores=scores)

def pattern_summary(data):
    out={}
    for policy,rows in data.items():
        metrics=[patterns.measure([n['on']['pitch'] for n in r['pairs']]) for r in rows]
        out[policy]=dict(n=len(rows),max_same_pitch_notes=max(r['longest_same_pitch_notes'] for r in metrics),same24=sum(r['longest_same_pitch_notes']==24 for r in metrics),
            direction_8plus=sum(r['strict_direction_8plus'] for r in metrics),equal_interval_7plus=sum(r['nonzero_equal_interval_7plus'] for r in metrics),primitive_period4=sum(bool(r['primitive_pitch_motif_three_repetitions']['4']) for r in metrics))
    return out

def main():
    records,vocab,tensors,_=t.b.t.setup();p=json.loads((t.R/'wide-notes-v336-protocol.json').read_text())
    for filename,key in [('scripts/train-wide-notes-v336.py','implementation_sha256'),('training/wide_note_model_v336.py','model_sha256'),('training/research-archives/macro-notes-v323/rows.json.gz','dataset_sha256'),('training/research-archives/macro-notes-v323/train-vocabulary.json','vocabulary_sha256')]:assert t.b.t.role.sha(ROOT/filename)==p[key]
    audit_protocol=json.loads((t.R/'input-identifiability-v335-protocol.json').read_text())
    assert t.b.t.role.sha(ROOT/'scripts/audit-input-identifiability-v335.py')==audit_protocol['implementation_sha256']
    assert t.b.t.role.sha(t.R/'input-identifiability-v335-audit.json')==p['input_audit_sha256'];input_check=source_audit(records)
    dp=t.R/'wide-notes-v336-draws.json';assert t.b.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text());prior=json.loads((t.R/'balanced-exits-v333-draws.json').read_text())
    for seed,batches in draws.items():
        assert batches==[r['balanced'] for r in prior[seed][:600]]
        for ids in batches:
            assert len(ids)==72 and all(records[i]['metadata']['split']=='train' for i in ids)
            for d in ('old','new'):
                for l in (1,2,3,4,8,16):assert sum(records[i]['metadata']['domain']==d and records[i]['metadata']['requested_length']==l for i in ids[:48])==4
                for kind in ('repeat_exit','repeat_continue'):assert sum(records[i]['metadata']['domain']==d and records[i]['metadata']['source_fullhistory_kind']==kind and records[i]['metadata']['requested_length']==16 for i in ids[48:])==6
    index=json.loads((t.R/'wide-notes-v336-training.json').read_text());nativep=json.loads((t.R/'macro-native-v325-protocol.json').read_text());cases={c['name']:c for c in nativep['cases']}
    pair_count=regenerated=0;reports=[];checks=[];eqs={}
    for item in index['results']:
        r=json.loads((t.R/item['report']).read_text());reports.append(r);assert r['all_updates_replayed_exactly'] and r['protocol_sha256']==t.b.t.role.sha(t.R/'wide-notes-v336-protocol.json')
        parent_path=t.R/f"balanced-exits-v333-balanced-{r['seed']}.json";assert t.b.t.role.sha(parent_path)==p['parents'][str(r['seed'])];parent=json.loads(parent_path.read_text())
        archive=t.b.A/parent['archive'];assert t.b.t.role.sha(archive)==parent['archive_sha256']
        with tarfile.open(archive) as tar:initial=load(tar.extractfile('model.safetensors').read())
        if r['seed'] not in eqs:
            torch.set_num_threads(4)
            eqs[r['seed']]=t.equivalence(t.make(vocab,initial,128,r['seed']),t.make(vocab,initial,256,r['seed']),tensors)
        actual_eq=eqs[r['seed']];reported_eq=r['initial_equivalence']
        assert actual_eq['source_views']==reported_eq['source_views']==66492
        assert actual_eq['tolerance']==reported_eq['tolerance']==3e-5
        # The preregistered criterion is a 3e-5 bound, not bit equality of
        # the *maximum approximation error* across separate float32 runs.
        for name in ('max_hidden_absolute_error','max_all_head_logit_absolute_error'):
            assert actual_eq[name]<3e-5 and reported_eq[name]<3e-5
        print('INITIAL_BOUND_VERIFIED',r['label'],actual_eq,reported_eq,flush=True)
        model=t.make(vocab,initial,r['width'],r['seed']);initial_model={k:v.clone() for k,v in model.state_dict().items()}
        archive=t.A/r['archive'];assert t.b.t.role.sha(archive)==r['archive_sha256']
        with tarfile.open(archive) as tar:wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
        state=torch.load(io.BytesIO(ob),weights_only=True,map_location='cpu');assert state['step']==600 and state['losses']==r['losses']
        model.load_state_dict(load(wb),strict=True);model.eval()
        initial_head_matches=torch.equal(model.pitch.weight,initial_model['pitch.weight']) and torch.equal(model.pitch.bias,initial_model['pitch.bias'])
        if r['width']==128:assert initial_head_matches
        # Historical v336 widening used unordered safetensors load iteration.
        # Full final artifacts can be verified, but the unrecorded wide initial
        # noise realization cannot be independently certified. v338 repairs it.
        assert t.b.cohort_scores(model,records,tensors,'train')==r['train'];assert t.b.t.source_score(model,records,tensors)==r['development']
        assert r['parameters']==sum(x.numel() for x in model.parameters())
        path=t.A/r['native']['archive'];assert t.b.t.role.sha(path)==r['native']['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summary=[]
        for policy,rows in data.items():
            names=set(cases) if policy=='sample' else set(nativep['greedy_unique_case_names']);assert len(rows)==len(names) and {x['name'] for x in rows}==names
            for x in rows:
                assert len(x['pairs'])==24 and x['flags']==flags([n['on']['pitch'] for n in x['pairs']])
                for pair in x['pairs']:
                    on,off=pair['on'],pair['off'];assert on['pitch']==off['pitch'] and 0<=on['pitch']<128 and on['inst']==off['inst']==1
                    assert 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0;pair_count+=1
            for suite in ('primary80','short30'):
                selected=[x for x in rows if x['suite']==suite];summary.append(dict(policy=policy,suite=suite,n=len(selected),flags={k:sum(x['flags'][k] for x in selected) for k in ('same4','same8','alternating8')}))
            torch.set_num_threads(1)
            for i in (0,len(rows)//2,len(rows)-1):
                x=rows[i];assert t.b.t.generate(model,cases[x['name']],vocab,policy)==x;regenerated+=24
        assert summary==r['native']['summaries']
        fail=t.fit_gates(r['train'],parent)+t.b.t.gates(r['development'],r['native'],parent['development'],parent['native'])['failures']
        assert fail==r['failures'] and (not fail)==r['passes_local_gates']
        earlier=json.loads((t.R/f"relative-readout-v329-relative-{r['seed']}.json").read_text());assert t.b.t.gates(r['development'],r['native'],earlier['after_source'],earlier['after_native'])==r['earlier_v329_gate']
        checks.append(dict(label=r['label'],parameters=r['parameters'],archive_and_metrics_verified=True,reconstructed_initial_unused_head_matches=initial_head_matches,initial_noise_reproducibility_certified=r['width']==128,patterns=pattern_summary(data)))
    comparisons=[]
    for seed in (17,29):
        n=next(r for r in reports if r['seed']==seed and r['width']==128);w=next(r for r in reports if r['seed']==seed and r['width']==256)
        comparisons.append(dict(seed=seed,wide_vs_narrow=t.b.t.gates(w['development'],w['native'],n['development'],n['native'])))
    assert comparisons==index['comparisons'] and pair_count==15840 and regenerated==576
    t.b.t.role.write(t.R/'wide-notes-v335-v336-verification.json',dict(complete=True,input_compatibility_independently_reconstructed=input_check,all_TRAIN_draws_checked=True,
        initialization_reproducible=False,legacy_widening_issue='Unordered parameter iteration changes assignment of sequential random noise; original full wide initial state was not stored. Never promote these legacy wide trials. Corrected v338 stores and cross-process verifies initialization.',reconstructed_widening_function_bounds=eqs,initial_native_pairs_reexecuted_by_trainer=15840,initial_native_not_all_reexecuted_by_verifier=True,
        candidate_updates=2400,training_program_exact_replay_updates=2400,full_archives_verified=4,new_final_native_pairs_structurally_checked=pair_count,
        selected_final_pairs_regenerated_exact=regenerated,other_final_pairs_not_independently_regenerated=True,checks=checks,pattern_scope='Exploratory after evaluation; not preregistered aesthetic gate.',installed=False,musicality_verified=False))
    print('VERIFIED',pair_count,regenerated,flush=True)

if __name__=='__main__':main()
