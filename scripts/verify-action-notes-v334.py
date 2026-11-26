"""Probability factorization, training provenance and native policy verification."""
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
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-action-notes-v334.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.relative_note_model_v329 import logits
from training.studio_task_learning import flags
ps=importlib.util.spec_from_file_location('patterns',ROOT/'scripts/audit-relative-patterns-v330.py');patterns=importlib.util.module_from_spec(ps);ps.loader.exec_module(patterns)

def pattern_summary(rows):
    measures=[patterns.measure([p['on']['pitch'] for p in r['pairs']]) for r in rows]
    return dict(n=len(rows),max_same_pitch_notes=max(r['longest_same_pitch_notes'] for r in measures),same24=sum(r['longest_same_pitch_notes']==24 for r in measures),
        direction_8plus=sum(r['strict_direction_8plus'] for r in measures),equal_interval_7plus=sum(r['nonzero_equal_interval_7plus'] for r in measures),primitive_period4=sum(bool(r['primitive_pitch_motif_three_repetitions']['4']) for r in measures))

def main():
    records,vocab,tensors,_=t.b.t.setup();p=json.loads((t.R/'action-notes-v334-protocol.json').read_text())
    assert t.b.t.role.sha(ROOT/'scripts/train-action-notes-v334.py')==p['implementation_sha256'] and t.b.t.role.sha(ROOT/'training/action_note_model_v334.py')==p['model_sha256']
    draws_path=t.R/'balanced-exits-v333-draws.json';assert t.b.t.role.sha(draws_path)==p['draws_sha256'];draws=json.loads(draws_path.read_text())
    prior_verification=json.loads((t.R/'balanced-exits-v333-verification.json').read_text());assert prior_verification['complete'] and prior_verification['all_TRAIN_draws_and_balances_checked']
    input_protocol=json.loads((t.R/'balanced-exits-v333-protocol.json').read_text())
    for filename,key in [('training/research-archives/macro-notes-v323/rows.json.gz','dataset_sha256'),('training/research-archives/macro-notes-v323/train-vocabulary.json','vocabulary_sha256')]:assert t.b.t.role.sha(ROOT/filename)==input_protocol[key]
    index=json.loads((t.R/'action-notes-v334-training.json').read_text());nativep=json.loads((t.R/'macro-native-v325-protocol.json').read_text());cases={c['name']:c for c in nativep['cases']}
    pairs=regenerated=0;results=[]
    for item in index['results']:
        r=json.loads((t.R/item['report']).read_text());assert r['all_updates_replayed_exactly'] and r['protocol_sha256']==t.b.t.role.sha(t.R/'action-notes-v334-protocol.json')
        parent_path=t.R/f"relative-readout-v329-relative-{r['seed']}.json";assert t.b.t.role.sha(parent_path)==p['initial_reports'][str(r['seed'])];parent=json.loads(parent_path.read_text())
        with tarfile.open(t.b.t.ARCHIVE/parent['archive']) as tar:initial=load(tar.extractfile('model.safetensors').read())
        model=t.make(vocab,initial)
        assert all(torch.equal(model.state_dict()[k],v) for k,v in initial.items())
        assert not bool(model.repeat.weight.any()) and not bool(model.repeat.bias.any())
        archive=t.A/r['archive'];assert t.b.t.role.sha(archive)==r['archive_sha256']
        with tarfile.open(archive) as tar:wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
        assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
        state=torch.load(io.BytesIO(ob),weights_only=True,map_location='cpu');assert state['step']==1000 and state['losses']==r['losses']
        model.load_state_dict(load(wb),strict=True);model.eval()
        assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
        # Exhaustive boundary support and normalized generative distribution.
        with torch.inference_mode():
            h=torch.randn(128,128,generator=torch.Generator().manual_seed(334));last=torch.arange(128);joint=model.pitch_logits(h,last);action,change=model.components(h,last)
            assert joint.shape==(128,128) and torch.isfinite(joint).all()
            assert torch.allclose(joint.logsumexp(-1),torch.zeros(128),atol=1e-6,rtol=0)
            assert torch.allclose(joint.exp()[torch.arange(128),last],action.sigmoid(),atol=1e-6,rtol=1e-6)
            expected=torch.where(action>=0,last,change.argmax(-1));assert torch.equal(model.greedy_pitch(h,last),expected)
        ids=draws[str(r['seed'])][0]['balanced'];h,joint=logits(model,tensors,ids);last=tensors['pitch'][ids,tensors['lengths'][ids]-1];y=tensors['y'][ids,0];same=y==last;action,change=model.components(h,last)
        decomposed=torch.nn.functional.binary_cross_entropy_with_logits(action,same.float())+torch.nn.functional.cross_entropy(change[~same],y[~same],reduction='sum')/len(ids)
        direct=torch.nn.functional.nll_loss(joint,y)
        assert torch.allclose(decomposed,direct,atol=1e-6,rtol=1e-6)
        # Action labels come only from gold pitch equality; future values cannot enter the encoder.
        a=model.heads(h,y,tensors['y'][ids,1])[0];z=model.heads(h,(y+23)%128,(tensors['y'][ids,1]+1)%len(vocab['duration_quarters']))[0];assert torch.equal(a,z)
        for policy in ('joint','hierarchical'):
            assert t.score(model,records,tensors,'train',policy)==r['train'][policy]
            assert t.score(model,records,tensors,'development',policy)==r['source'][policy]
        path=t.A/r['native']['archive'];assert t.b.t.role.sha(path)==r['native']['sha256'];native=json.loads(gzip.decompress(path.read_bytes()));summaries=[];descriptive={}
        for policy,rows in native.items():
            names=set(cases) if policy=='sample' else set(nativep['greedy_unique_case_names']);assert len(rows)==len(names) and {x['name'] for x in rows}==names
            for x in rows:
                assert len(x['pairs'])==24 and x['flags']==flags([n['on']['pitch'] for n in x['pairs']])
                for pair in x['pairs']:
                    on,off=pair['on'],pair['off'];assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and 0<=on['pitch']<128
                    assert 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0;pairs+=1
            descriptive[policy]=pattern_summary(rows)
            for suite in ('primary80','short30'):
                subset=[x for x in rows if x['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(subset),flags={k:sum(x['flags'][k] for x in subset) for k in ('same4','same8','alternating8')}))
            torch.set_num_threads(1)
            for i in (0,len(rows)//2,len(rows)-1):
                x=rows[i];assert t.generate(model,cases[x['name']],vocab,policy)==x;regenerated+=24
        assert summaries==r['native']['summaries']
        control=json.loads((t.R/f"balanced-exits-v333-balanced-{r['seed']}.json").read_text());gates={}
        for policy in ('joint','hierarchical'):
            mapped=dict(summaries=[dict(row,policy='greedy' if row['policy']==policy else row['policy']) for row in r['native']['summaries'] if row['policy'] in ('sample',policy)])
            failures=list(t.b.t.gates(r['source'][policy],mapped,parent['after_source'],parent['after_native'])['failures'])
            for d in ('old','new'):
                c=r['train'][policy][d]['16']['cohorts']
                if c['repeat_exit']['correct']/c['repeat_exit']['n']<.7:failures.append(d+'/TRAIN_exit_below70pct')
                if c['repeat_continue']['correct']/c['repeat_continue']['n']<.9:failures.append(d+'/TRAIN_continue_below90pct')
                if c['background']['correct']<control['baseline_train'][d]['background']['correct']:failures.append(d+'/TRAIN_background')
            gates[policy]=dict(passes_all=not failures,failures=failures)
        assert gates==r['gates']
        control_data=json.loads(gzip.decompress((t.b.A/control['native']['archive']).read_bytes()))
        results.append(dict(seed=r['seed'],source_fit_and_gates_verified=True,exploratory_patterns=descriptive,control_patterns={k:pattern_summary(v) for k,v in control_data.items()}))
    assert pairs==10560 and regenerated==432
    t.b.t.role.write(t.R/'action-notes-v334-verification.json',dict(complete=True,candidate_updates=2000,training_program_exact_replay_updates=2000,full_archives_verified=2,
        all128_by128_marginal_support_and_normalization_verified=True,same_pitch_in_marginal_always_available=True,proper_likelihood_BCE_plus_conditional_equivalence=True,
        native_pairs_structurally_checked=pairs,selected_native_pairs_regenerated_exact=regenerated,other_pairs_not_independently_regenerated=True,
        pattern_scope='Exploratory after evaluation, not preregistered aesthetic gate.',pattern_implementation_sha256=t.b.t.role.sha(ROOT/'scripts/audit-relative-patterns-v330.py'),results=results,installed=False,musicality_verified=False))
    print('VERIFIED',pairs,regenerated,flush=True)

if __name__=='__main__':main()
