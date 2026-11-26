"""Matched TRAIN rehearsal: repeat exits AND legitimate continuations, no inference rules."""
import gzip
import importlib.util
import json
import random
import sys
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('relative',ROOT/'scripts/train-relative-readout-v329.py')
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
from training.relative_note_model_v329 import logits
R=ROOT/'training/reports';A=ROOT/'training/research-archives/balanced-exits-v333';C=Path('/workspace/pretrained-model-cache/balanced-exits-v333');STEPS=1000

def cohort_scores(model,records,tensors,split):
    model.eval();torch.set_num_threads(4);out={}
    for domain in ('old','new'):
        out[domain]={}
        for kind in ('background','repeat_continue','repeat_exit'):
            ids=[i for i,r in enumerate(records) if r['metadata']['split']==split and r['metadata']['domain']==domain and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind']==kind]
            if not ids:continue
            correct=pred_same=target_same=0;mass=0.
            with torch.inference_mode():
                for j in range(0,len(ids),256):
                    batch=ids[j:j+256];_,p=logits(model,tensors,batch);y=tensors['y'][batch,0];last=tensors['pitch'][batch,tensors['lengths'][batch]-1]
                    correct+=int((p.argmax(-1)==y).sum());pred_same+=int((p.argmax(-1)==last).sum());target_same+=int((y==last).sum());mass+=float(p.softmax(-1)[torch.arange(len(batch)),last].sum())
            out[domain][kind]=dict(n=len(ids),correct=correct,pred_same=pred_same,target_same=target_same,mean_repeat_probability=mass/len(ids))
    return out

def build_draws(records,seed):
    rng=random.Random(seed+333000);lookup={(r['metadata']['domain'],r['metadata']['source_row'],r['metadata']['requested_length']):i for i,r in enumerate(records)}
    pools={d:sorted({r['metadata']['source_row'] for r in records if r['metadata']['domain']==d and r['metadata']['split']=='train'}) for d in ('old','new')}
    strata={(d,k):[i for i,r in enumerate(records) if r['metadata']['domain']==d and r['metadata']['split']=='train' and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind']==k] for d in pools for k in ('repeat_exit','repeat_continue')}
    assert all(strata.values());batches=[]
    for step in range(STEPS):
        common=[lookup[d,rng.choice(pools[d]),length] for d in pools for length in (1,2,3,4,8,16) for _ in range(4)]
        control=[lookup[d,rng.choice(pools[d]),16] for d in pools for _ in range(12)]
        balanced=[rng.choice(strata[d,k]) for d in pools for k in ('repeat_exit','repeat_continue') for _ in range(6)]
        batches.append(dict(uniform=common+control,balanced=common+balanced))
    return batches

def train_run(model,tensors,batches,seed,callback=None,expected=None):
    torch.set_num_threads(4);torch.manual_seed(seed+333000)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003);losses=[]
    for step,ids in enumerate(batches):
        model.train();optimizer.zero_grad(set_to_none=True);value=t.loss(model,tensors,ids);losses.append(float(value.detach()))
        if expected is not None:assert losses[-1]==expected[step],step
        value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
        if callback and (step+1)%200==0:callback(model,optimizer,step+1,losses)
    return optimizer,losses

def main():
    records,vocab,tensors,_=t.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
    draws={str(seed):build_draws(records,seed) for seed in (17,29)};t.role.freeze(R/'balanced-exits-v333-draws.json',draws)
    parents={str(seed):json.loads((R/f'relative-readout-v329-relative-{seed}.json').read_text()) for seed in (17,29)}
    base=json.loads((R/'relative-readout-v329-protocol.json').read_text());native=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=native['cases'];names=set(native['greedy_unique_case_names']);unique=[c for c in cases if c['name'] in names]
    p=dict(date='2026-11-26',seeds=[17,29],arms=['uniform','balanced'],updates_each=STEPS,lr=.0003,
        initial_reports={str(seed):t.role.sha(R/f'relative-readout-v329-relative-{seed}.json') for seed in (17,29)},initial_archives={seed:r['archive_sha256'] for seed,r in parents.items()},
        model_sha256=t.role.sha(ROOT/'training/relative_note_model_v329.py'),base_model_sha256=t.role.sha(ROOT/'training/macro_note_model_v324.py'),implementation_sha256=t.role.sha(Path(__file__)),
        dataset_sha256=t.role.sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'),vocabulary_sha256=t.role.sha(ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json'),draws_sha256=t.role.sha(R/'balanced-exits-v333-draws.json'),
        objective='Same v329 full pitch/rhythm/interval objective in both arms. Both start same-seed v329 relative final model with new AdamW/dropout stream. Same-note/all128pitches available, no runtime bans/repairs.',
        draws='Common48 TRAINmixed:24/domain,4/contextlength. Uniform extra24 L16:12/domain. Balanced extra24 L16:6natural repeat exits and6legitimate repeat continuations per domain. No invented/relabelled target, no DEV sampling, no new repertoire.',
        acceptance='Both seeds must fit >=70% TRAIN exits in both domains, retain >=90% TRAIN genuine continuation accuracy, and not reduce TRAIN background correct vs parent. Also retain DEV pitch correct/NLL/cohorts atL1/2/16 and per-suite sampled/greedy Same8/AB8 vs same-seed v329 parent. Compare balanced vs matched uniform too. Diagnostic gates, never automatic promotion; wider patterns still need review.',
        evaluation='Parent native results reused, not counted as new notes. All DEV lengths/cohorts, TRAIN L16 strata, 110sample+55uniquegreedy trajectories x24notes per candidate, no checkpoint selection by DEV.',frozen_before_training=True,installed=False)
    t.role.freeze(R/'balanced-exits-v333-protocol.json',p);results=[]
    for seed in (17,29):
        parent=parents[str(seed)];archive=t.ARCHIVE/parent['archive'];assert t.role.sha(archive)==parent['archive_sha256']
        with tarfile.open(archive) as tar:initial=load(tar.extractfile('model.safetensors').read())
        def make():
            model=t.make(vocab,'relative',base['parents'][str(seed)]);model.load_state_dict(initial,strict=True);return model
        baseline_train=cohort_scores(make(),records,tensors,'train')
        for arm in ('uniform','balanced'):
            label=f'{arm}-{seed}';rp=R/f'balanced-exits-v333-{label}.json'
            if rp.exists():
                result=json.loads(rp.read_text());assert result['protocol_sha256']==t.role.sha(R/'balanced-exits-v333-protocol.json');results.append(result);continue
            model=make();batches=[r[arm] for r in draws[str(seed)]]
            def save(m,o,step,losses):
                save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,losses[-1],flush=True)
            opt,losses=train_run(model,tensors,batches,seed,save);rng=torch.get_rng_state().clone()
            train_score=cohort_scores(model,records,tensors,'train');dev_score=t.source_score(model,records,tensors)
            native_score=t.native_score(model,vocab,cases,unique,A/(label+'-native.json.gz'))
            retention=t.gates(dev_score,native_score,parent['after_source'],parent['after_native']);failures=list(retention['failures'])
            for domain in ('old','new'):
                exit_=train_score[domain]['repeat_exit'];genuine=train_score[domain]['repeat_continue'];background=train_score[domain]['background']
                if exit_['correct']/exit_['n']<.7:failures.append(domain+'/TRAIN_exit_below70pct')
                if genuine['correct']/genuine['n']<.9:failures.append(domain+'/TRAIN_continue_below90pct')
                if background['correct']<baseline_train[domain]['background']['correct']:failures.append(domain+'/TRAIN_background')
            replay=make();ro,_=train_run(replay,tensors,batches,seed,expected=losses);t.role.same_tree(model.state_dict(),replay.state_dict());t.role.same_tree(opt.state_dict(),ro.state_dict());assert torch.equal(torch.get_rng_state(),rng)
            weights=C/f'{label}-{STEPS}.safetensors';state=C/f'{label}-{STEPS}-optimizer.pt';backup=A/(label+'-model-and-optimizer.tar.gz')
            with tarfile.open(backup,'w:gz') as tar:tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
            result=dict(label=label,seed=seed,arm=arm,protocol_sha256=t.role.sha(R/'balanced-exits-v333-protocol.json'),updates=STEPS,losses=losses,
                baseline_train=baseline_train,train=train_score,development=dev_score,native=native_score,failures=failures,passes_all=not failures,
                all_updates_replayed_exactly=True,archive=backup.name,archive_sha256=t.role.sha(backup),weights_sha256=t.role.sha(weights),optimizer_sha256=t.role.sha(state),installed=False)
            t.role.write(rp,result);results.append(result);print('DONE',label,train_score,'NATIVE',native_score['summaries'],'FAIL',failures,flush=True)
    comparisons=[]
    for seed in (17,29):
        a=next(r for r in results if r['seed']==seed and r['arm']=='uniform');b=next(r for r in results if r['seed']==seed and r['arm']=='balanced')
        comparisons.append(dict(seed=seed,balanced_vs_uniform=t.gates(b['development'],b['native'],a['development'],a['native'])))
    t.role.write(R/'balanced-exits-v333-training.json',dict(complete=True,candidate_updates=4000,verification_replay_updates=4000,
        results=[dict(label=r['label'],report=f"balanced-exits-v333-{r['label']}.json") for r in results],comparisons=comparisons,both_balanced_pass=all(r['passes_all'] for r in results if r['arm']=='balanced'),installed=False,musicality_verified=False))

if __name__=='__main__':main()
