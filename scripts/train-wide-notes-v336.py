"""Matched continuation of width128 vs function-preserving widened256 GRU."""
import gzip
import importlib.util
import json
import sys
import tarfile
import time
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('balanced',ROOT/'scripts/train-balanced-exits-v333.py')
b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
from training.wide_note_model_v336 import WideNoteModel,widen
from training.relative_note_model_v329 import encode_batch
R=b.R;A=ROOT/'training/research-archives/wide-notes-v336';C=Path('/workspace/pretrained-model-cache/wide-notes-v336');STEPS=600

def make(vocab,initial,width,seed):
    model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),width)
    model.load_state_dict(initial if width==128 else widen(initial,seed),strict=True)
    return model

def equivalence(narrow,wide,tensors):
    narrow.eval();wide.eval();max_hidden=max_head=0.
    with torch.inference_mode():
        for start in range(0,len(tensors['y']),256):
            ids=list(range(start,min(start+256,len(tensors['y']))));y=tensors['y'][ids]
            x=encode_batch(narrow,tensors,ids);z=encode_batch(wide,tensors,ids)
            max_hidden=max(max_hidden,float((torch.cat([x,x],1)-z).abs().max()))
            for a,c in zip(narrow.heads(x,y[:,0],y[:,1]),wide.heads(z,y[:,0],y[:,1])):
                max_head=max(max_head,float((a-c).abs().max()))
    assert max_hidden<3e-5 and max_head<3e-5,(max_hidden,max_head)
    return dict(source_views=len(tensors['y']),max_hidden_absolute_error=max_hidden,max_all_head_logit_absolute_error=max_head,tolerance=3e-5,scope='Float32 eval only; training dropout masks and wider parameterization differ.')

def fit_gates(train,parent):
    failures=[]
    for d in ('old','new'):
        a=train[d]
        if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:failures.append(d+'/TRAIN_exit_below70pct')
        if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:failures.append(d+'/TRAIN_continue_below90pct')
        if a['background']['correct']<parent['train'][d]['background']['correct']:failures.append(d+'/TRAIN_background')
    return failures

def main():
    records,vocab,tensors,_=b.t.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
    draws=json.loads((R/'balanced-exits-v333-draws.json').read_text());batches={str(seed):[x['balanced'] for x in draws[str(seed)][:STEPS]] for seed in (17,29)}
    b.t.role.freeze(R/'wide-notes-v336-draws.json',batches)
    parents={str(seed):json.loads((R/f'balanced-exits-v333-balanced-{seed}.json').read_text()) for seed in (17,29)}
    protocol=dict(date='2026-11-26',seeds=[17,29],widths=[128,256],updates_each=STEPS,lr=.0003,
        parents={str(seed):b.t.role.sha(R/f'balanced-exits-v333-balanced-{seed}.json') for seed in (17,29)},draws_sha256=b.t.role.sha(R/'wide-notes-v336-draws.json'),
        model_sha256=b.t.role.sha(ROOT/'training/wide_note_model_v336.py'),implementation_sha256=b.t.role.sha(Path(__file__)),dataset_sha256=b.t.role.sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'),vocabulary_sha256=b.t.role.sha(ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json'),
        input_audit_sha256=b.t.role.sha(R/'input-identifiability-v335-audit.json'),
        intervention='Width128control loads v333balanced final. Width256duplicates units, splits outgoing weights with fixed zero-sum .001 noise. Initial eval equivalence checked all66492pastviews/allheads within3e-5; complete initial native outputs must match parent. Not exact float equality or pure capacity isolation: parameterization, symmetry breaking and training dropout draws differ.',
        training='Both fresh AdamW3e-4, same first600v333balancedTRAIN-only72batches, same full pitch/rhythm/interval objective. Same seed reset; dropout shapes differ. No action head/hierarchical decoding. All128nextpitches including same retained, no output correction.',
        gates='Same TRAINfit threshold70%exit/90%genuine, background no worse than v333parent; DEVcorrect/NLL/cohorts and per-suite sampled/greedySame8/AB8 no worse than same-seed v333parent. Width256vs128matched comparison too. Gates are local diagnostic retention, not overall readiness: v333parents already rejected. Compare earlier v329reference separately; no automatic promotion.',
        evaluation='AllTRAINL16strata, allDEVlengths/cohorts,110sample+55uniquegreedycases x24notes after training. Parent output archive reused for initial-equivalence check. No DEVcheckpoint selection; wider patterns and human quality still required.',frozen_before_training=True,installed=False)
    b.t.role.freeze(R/'wide-notes-v336-protocol.json',protocol)
    nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[c for c in cases if c['name'] in names];results=[]
    for seed in (17,29):
        parent=parents[str(seed)];archive=b.A/parent['archive'];assert b.t.role.sha(archive)==parent['archive_sha256']
        with tarfile.open(archive) as tar:initial=load(tar.extractfile('model.safetensors').read())
        eq=equivalence(make(vocab,initial,128,seed),make(vocab,initial,256,seed),tensors)
        print('INITIAL_EQ',seed,eq,flush=True)
        original_native=json.loads(gzip.decompress((b.A/parent['native']['archive']).read_bytes()))
        for width in (128,256):
            label=f'width{width}-seed{seed}';rp=R/f'wide-notes-v336-{label}.json'
            if rp.exists():
                r=json.loads(rp.read_text());assert r['protocol_sha256']==b.t.role.sha(R/'wide-notes-v336-protocol.json');results.append(r);continue
            model=make(vocab,initial,width,seed);model.eval();torch.set_num_threads(1)
            # Re-execute every initial trajectory; small numeric differences must not alter notes.
            for policy,cc in [('sample',cases),('greedy',unique)]:
                regenerated=[b.t.generate(model,c,vocab,policy) for c in cc]
                assert regenerated==original_native[policy],(seed,width,policy,'Initial native behavior changed')
            def save(m,o,step,losses):
                save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,losses[-1],flush=True)
            opt,losses=b.train_run(model,tensors,batches[str(seed)],seed,save);rng=torch.get_rng_state().clone()
            train=b.cohort_scores(model,records,tensors,'train');dev=b.t.source_score(model,records,tensors)
            native=b.t.native_score(model,vocab,cases,unique,A/(label+'-native.json.gz'))
            fail=fit_gates(train,parent)+b.t.gates(dev,native,parent['development'],parent['native'])['failures']
            earlier=json.loads((R/f'relative-readout-v329-relative-{seed}.json').read_text())
            earlier_gate=b.t.gates(dev,native,earlier['after_source'],earlier['after_native'])
            replay=make(vocab,initial,width,seed);ro,_=b.train_run(replay,tensors,batches[str(seed)],seed,expected=losses);b.t.role.same_tree(model.state_dict(),replay.state_dict());b.t.role.same_tree(opt.state_dict(),ro.state_dict());assert torch.equal(torch.get_rng_state(),rng)
            weights=C/f'{label}-{STEPS}.safetensors';state=C/f'{label}-{STEPS}-optimizer.pt';backup=A/(label+'-model-and-optimizer.tar.gz')
            with tarfile.open(backup,'w:gz') as tar:tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
            r=dict(seed=seed,width=width,label=label,parameters=sum(p.numel() for p in model.parameters()),protocol_sha256=b.t.role.sha(R/'wide-notes-v336-protocol.json'),initial_equivalence=eq,initial_native_pairs_exact=len(cases+unique)*24,
                updates=STEPS,losses=losses,train=train,development=dev,native=native,failures=fail,passes_local_gates=not fail,earlier_v329_gate=earlier_gate,
                all_updates_replayed_exactly=True,archive=backup.name,archive_sha256=b.t.role.sha(backup),weights_sha256=b.t.role.sha(weights),optimizer_sha256=b.t.role.sha(state),installed=False)
            b.t.role.write(rp,r);results.append(r);print('DONE',label,train,'NATIVE',native['summaries'],'FAIL',fail,flush=True)
    comparisons=[]
    for seed in (17,29):
        n=next(r for r in results if r['seed']==seed and r['width']==128);w=next(r for r in results if r['seed']==seed and r['width']==256)
        comparisons.append(dict(seed=seed,wide_vs_narrow=b.t.gates(w['development'],w['native'],n['development'],n['native'])))
    b.t.role.write(R/'wide-notes-v336-training.json',dict(complete=True,candidate_updates=STEPS*4,verification_replay_updates=STEPS*4,initial_native_pairs_regenerated=4*165*24,new_final_native_pairs=4*165*24,
        results=[dict(label=r['label'],report=f"wide-notes-v336-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))

if __name__=='__main__':main()
