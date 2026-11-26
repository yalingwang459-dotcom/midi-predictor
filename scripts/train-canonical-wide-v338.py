"""Repair v336 initial-noise reproducibility; two new wide trials, controls reused."""
import gzip
import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('old',ROOT/'scripts/train-wide-notes-v336.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.wide_note_model_v336 import WideNoteModel
from training.canonical_widen_v338 import canonical_widen
R=t.R;A=ROOT/'training/research-archives/canonical-wide-v338';C=Path('/workspace/pretrained-model-cache/canonical-wide-v338')

def initial_state(seed):
    parent=json.loads((R/f'balanced-exits-v333-balanced-{seed}.json').read_text());archive=t.b.A/parent['archive'];assert t.b.t.role.sha(archive)==parent['archive_sha256']
    with tarfile.open(archive) as tar:initial=load(tar.extractfile('model.safetensors').read())
    return parent,initial

def initial_file(seed,path):
    parent,initial=initial_state(seed);state=canonical_widen(initial,seed)
    reverse=canonical_widen(dict(reversed(list(initial.items()))),seed)
    assert all(torch.equal(v,reverse[k]) for k,v in state.items())
    save_file(state,str(path));return parent,initial

def main():
    records,vocab,tensors,_=t.b.t.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
    draws=json.loads((R/'wide-notes-v336-draws.json').read_text());nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[c for c in cases if c['name'] in names]
    p=dict(date='2026-11-26',seeds=[17,29],width=256,updates_each=600,lr=.0003,
        correction='v336 used sequential noise over unordered safetensors load items. v338 sorts names, stores full initial weights, checks reversed dict order and exact file hash in a fresh Python process. Legacy wide trials retained/rejected; no training results overwritten.',
        intervention='Same width976156parameter architecture, parent v333balanced, first600v333balanced72batches, objective/optimizer/dropout as v336. New canonical noise realization. Width128v336 controls reused (1200controlupdates are not new). No output caps, hierarchical action head or repair.',
        gates='Same fixed v336 TRAINfit70%exit/90%genuine/background and DEV/native retention gates. Compare to v333parent and matched v336narrow; rejected parent retention is not overall musicality. No automatic promotion.',
        model_sha256=t.b.t.role.sha(ROOT/'training/canonical_widen_v338.py'),architecture_sha256=t.b.t.role.sha(ROOT/'training/wide_note_model_v336.py'),implementation_sha256=t.b.t.role.sha(Path(__file__)),
        draws_sha256=t.b.t.role.sha(R/'wide-notes-v336-draws.json'),parents={str(seed):t.b.t.role.sha(R/f'balanced-exits-v333-balanced-{seed}.json') for seed in (17,29)},
        frozen_before_training=True,independent_replay='Verifier restores archived initial state in a separate process, reexecutes all1200updates, checks finalweights/optimizer/RNG/losses. Replay pending in producer report until separate verification.',installed=False)
    t.b.t.role.freeze(R/'canonical-wide-v338-protocol.json',p);results=[]
    for seed in (17,29):
        rp=R/f'canonical-wide-v338-seed{seed}.json'
        if rp.exists():
            r=json.loads(rp.read_text());assert r['protocol_sha256']==t.b.t.role.sha(R/'canonical-wide-v338-protocol.json');results.append(r);continue
        init=C/f'seed{seed}-initial.safetensors';parent,initial=initial_file(seed,init)
        child=C/f'seed{seed}-child-initial.safetensors'
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--initial-check',str(seed),str(child)],check=True)
        assert t.b.t.role.sha(init)==t.b.t.role.sha(child),'Cross-process initial file mismatch'
        model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);model.load_state_dict(load_file(str(init)),strict=True)
        eq=t.equivalence(t.make(vocab,initial,128,seed),model,tensors);model.eval();torch.set_num_threads(1)
        original=json.loads(gzip.decompress((t.b.A/parent['native']['archive']).read_bytes()))
        for policy,cc in [('sample',cases),('greedy',unique)]:assert [t.b.t.generate(model,c,vocab,policy) for c in cc]==original[policy]
        print('INITIAL_VERIFIED',seed,t.b.t.role.sha(init),eq,flush=True)
        def save(m,o,step,losses):
            save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'seed{seed}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),C/f'seed{seed}-{step}-optimizer.pt');print('TRAIN',seed,step,losses[-1],flush=True)
        opt,losses=t.b.train_run(model,tensors,draws[str(seed)],seed,save)
        train=t.b.cohort_scores(model,records,tensors,'train');dev=t.b.t.source_score(model,records,tensors);native=t.b.t.native_score(model,vocab,cases,unique,A/f'seed{seed}-native.json.gz')
        fail=t.fit_gates(train,parent)+t.b.t.gates(dev,native,parent['development'],parent['native'])['failures']
        control=json.loads((R/f'wide-notes-v336-width128-seed{seed}.json').read_text());control_comparison=t.b.t.gates(dev,native,control['development'],control['native'])
        weights=C/f'seed{seed}-600.safetensors';state=C/f'seed{seed}-600-optimizer.pt';backup=A/f'seed{seed}-initial-model-optimizer.tar.gz'
        with tarfile.open(backup,'w:gz') as tar:tar.add(init,arcname='initial.safetensors');tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
        r=dict(seed=seed,width=256,parameters=sum(p.numel() for p in model.parameters()),updates=600,protocol_sha256=t.b.t.role.sha(R/'canonical-wide-v338-protocol.json'),initial_sha256=t.b.t.role.sha(init),cross_process_initial_sha256=t.b.t.role.sha(child),reversed_order_initial_equal=True,initial_equivalence=eq,initial_native_pairs_exact=3960,
            losses=losses,train=train,development=dev,native=native,failures=fail,passes_local_gates=not fail,matched_narrow_comparison=control_comparison,
            independent_replay_pending=True,archive=backup.name,archive_sha256=t.b.t.role.sha(backup),weights_sha256=t.b.t.role.sha(weights),optimizer_sha256=t.b.t.role.sha(state),installed=False)
        t.b.t.role.write(rp,r);results.append(r);print('DONE',seed,train,'NATIVE',native['summaries'],'FAIL',fail,flush=True)
    t.b.t.role.write(R/'canonical-wide-v338-training.json',dict(complete=True,new_candidate_updates=1200,reused_narrow_control_updates_not_new=1200,
        independent_replay_pending=True,results=[dict(seed=r['seed'],report=f"canonical-wide-v338-seed{r['seed']}.json") for r in results],installed=False,musicality_verified=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--initial-check':initial_file(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
