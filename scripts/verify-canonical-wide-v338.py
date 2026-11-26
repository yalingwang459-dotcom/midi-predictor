"""Cross-process full optimizer replay from archived canonical initial weights."""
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
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-canonical-wide-v338.py')
s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
from training.wide_note_model_v336 import WideNoteModel
from training.canonical_widen_v338 import canonical_widen
ps=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-wide-notes-v335-v336.py');checks=importlib.util.module_from_spec(ps);ps.loader.exec_module(checks)
from training.studio_task_learning import flags

def main():
    records,vocab,tensors,_=s.t.b.t.setup();p=json.loads((s.R/'canonical-wide-v338-protocol.json').read_text())
    for file,key in [('scripts/train-canonical-wide-v338.py','implementation_sha256'),('training/canonical_widen_v338.py','model_sha256'),('training/wide_note_model_v336.py','architecture_sha256')]:assert s.t.b.t.role.sha(ROOT/file)==p[key]
    dp=s.R/'wide-notes-v336-draws.json';assert s.t.b.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text())
    legacy=json.loads((s.R/'wide-notes-v335-v336-verification.json').read_text());assert legacy['complete'] and legacy['all_TRAIN_draws_checked'] and not legacy['initialization_reproducible']
    index=json.loads((s.R/'canonical-wide-v338-training.json').read_text());nativep=json.loads((s.R/'macro-native-v325-protocol.json').read_text());cases={c['name']:c for c in nativep['cases']};results=[];updates=paircount=regenerated=0
    for item in index['results']:
        r=json.loads((s.R/item['report']).read_text());assert r['protocol_sha256']==s.t.b.t.role.sha(s.R/'canonical-wide-v338-protocol.json')
        parentp=s.R/f"balanced-exits-v333-balanced-{r['seed']}.json";assert s.t.b.t.role.sha(parentp)==p['parents'][str(r['seed'])];parent,old_initial=s.initial_state(r['seed'])
        archive=s.A/r['archive'];assert s.t.b.t.role.sha(archive)==r['archive_sha256']
        with tarfile.open(archive) as tar:
            ib=tar.extractfile('initial.safetensors').read();wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==r['cross_process_initial_sha256']
        assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
        initial=load(ib);generated=canonical_widen(old_initial,r['seed']);reversed_generated=canonical_widen(dict(reversed(list(old_initial.items()))),r['seed'])
        assert all(torch.equal(v,generated[k]) and torch.equal(v,reversed_generated[k]) for k,v in initial.items())
        model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);model.load_state_dict(initial,strict=True)
        state=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True);assert state['step']==600 and state['losses']==r['losses']
        optimizer,losses=s.t.b.train_run(model,tensors,draws[str(r['seed'])],r['seed'],expected=r['losses']);updates+=600
        s.t.b.t.role.same_tree(model.state_dict(),load(wb));s.t.b.t.role.same_tree(optimizer.state_dict(),state['optimizer']);assert torch.equal(torch.get_rng_state(),state['rng'])
        assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
        assert s.t.b.cohort_scores(model,records,tensors,'train')==r['train'] and s.t.b.t.source_score(model,records,tensors)==r['development']
        path=s.A/r['native']['archive'];assert s.t.b.t.role.sha(path)==r['native']['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summaries=[]
        for policy,rows in data.items():
            names=set(cases) if policy=='sample' else set(nativep['greedy_unique_case_names']);assert len(rows)==len(names) and {x['name'] for x in rows}==names
            for x in rows:
                assert len(x['pairs'])==24 and x['flags']==flags([a['on']['pitch'] for a in x['pairs']])
                for pair in x['pairs']:
                    on,off=pair['on'],pair['off'];assert on['pitch']==off['pitch'] and 0<=on['pitch']<128 and on['inst']==off['inst']==1
                    assert 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0;paircount+=1
            for suite in ('primary80','short30'):
                subset=[x for x in rows if x['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(subset),flags={k:sum(x['flags'][k] for x in subset) for k in ('same4','same8','alternating8')}))
            torch.set_num_threads(1)
            for i in (0,len(rows)//2,len(rows)-1):
                x=rows[i];assert s.t.b.t.generate(model,cases[x['name']],vocab,policy)==x;regenerated+=24
        assert summaries==r['native']['summaries']
        fail=s.t.fit_gates(r['train'],parent)+s.t.b.t.gates(r['development'],r['native'],parent['development'],parent['native'])['failures']
        assert fail==r['failures'] and (not fail)==r['passes_local_gates']
        control=json.loads((s.R/f"wide-notes-v336-width128-seed{r['seed']}.json").read_text());assert s.t.b.t.gates(r['development'],r['native'],control['development'],control['native'])==r['matched_narrow_comparison']
        results.append(dict(seed=r['seed'],initial_state_exact_and_order_independent=True,full_training_replayed_in_separate_process_exact=True,all_source_and_gates_recomputed=True,patterns=checks.pattern_summary(data)))
        print('VERIFIED_SEED',r['seed'],flush=True)
    assert updates==1200 and paircount==7920 and regenerated==288
    s.t.b.t.role.write(s.R/'canonical-wide-v338-verification.json',dict(complete=True,new_candidate_updates=1200,independent_cross_process_replay_updates=updates,full_initial_final_optimizer_archives_verified=2,
        initialization_order_independent_and_cross_process_equal=True,new_final_native_pairs_structurally_checked=paircount,selected_final_pairs_regenerated_exact=regenerated,
        other_final_pairs_not_independently_regenerated=True,results=results,pattern_scope='Post-trial descriptive audit, not musicality acceptance.',installed=False,musicality_verified=False))

if __name__=='__main__':main()
