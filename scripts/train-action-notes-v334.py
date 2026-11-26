"""Proper repeat/change marginal likelihood and explicit hierarchical decoding."""
import gzip
import importlib.util
import json
import sys
import tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('balanced',ROOT/'scripts/train-balanced-exits-v333.py')
b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
from training.action_note_model_v334 import ActionNoteModel
from training.macro_note_model_v324 import note_arrays,qfloat
from training.relative_note_model_v329 import logits,loss
from training.studio_task_learning import flags
R=b.R;A=ROOT/'training/research-archives/action-notes-v334';C=Path('/workspace/pretrained-model-cache/action-notes-v334')

def make(vocab,initial):
    m=ActionNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']))
    info=m.load_state_dict(initial,strict=False)
    assert info.missing_keys==['repeat.weight','repeat.bias'] and not info.unexpected_keys
    return m

def score(model,records,tensors,split,policy):
    model.eval();torch.set_num_threads(4);result={}
    for domain in ('old','new'):
        result[domain]={}
        for length in (1,2,3,4,8,16):
            ids=[i for i,r in enumerate(records) if r['metadata']['domain']==domain and r['metadata']['split']==split and r['metadata']['requested_length']==length]
            def evaluate(chosen):
                correct=pred_same=target_same=0;nll=0.
                with torch.inference_mode():
                    for start in range(0,len(chosen),256):
                        batch=chosen[start:start+256];h,p=logits(model,tensors,batch);last=tensors['pitch'][batch,tensors['lengths'][batch]-1];y=tensors['y'][batch,0]
                        pred=p.argmax(-1) if policy=='joint' else model.greedy_pitch(h,last)
                        correct+=int((pred==y).sum());pred_same+=int((pred==last).sum());target_same+=int((y==last).sum());nll+=float(torch.nn.functional.nll_loss(p,y,reduction='sum'))
                return dict(n=len(chosen),correct=correct,pitch_nll=nll/len(chosen),pred_same=pred_same,target_same=target_same)
            item=evaluate(ids);item['cohorts']={}
            if length==16 or split=='development':
                for kind in ('background','repeat_continue','repeat_exit'):
                    selected=[i for i in ids if records[i]['metadata']['source_fullhistory_kind']==kind]
                    if selected:item['cohorts'][kind]=evaluate(selected)
            result[domain][str(length)]=item
    return result

def generate(model,case,vocab,policy):
    history=[]
    for on,off in zip(case['events'][::2],case['events'][1::2]):
        history.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_quarters=str(Q(str(on['time']))*Q(4,3)) if history else '0',duration_quarters=str(Q(str(off['time']))*Q(4,3))))
    rng=torch.Generator().manual_seed(case['seed']);pairs=[]
    def choose(scores):return int(torch.multinomial(scores.softmax(-1)[0],1,generator=rng)) if policy=='sample' else int(scores.argmax(-1))
    model.eval()
    with torch.inference_mode():
        for _ in range(24):
            p,i,n,l=note_arrays(history);h=model.encode(p[None],i[None],n[None],torch.tensor([l]));last=torch.tensor([history[-1]['pitch']])
            pitch=int(model.greedy_pitch(h,last)) if policy=='hierarchical' else choose(model.pitch_logits(h,last))
            c=h+model.next_pitch(torch.tensor([pitch]));duration=choose(model.duration(c.tanh()));wait=choose(model.wait((c+model.duration_emb(torch.tensor([duration]))).tanh()))
            dq=vocab['duration_quarters'][duration];wq=vocab['wait_quarters'][wait];vel=history[-1]['velocity']
            pairs.append(dict(on=dict(inst=1,pitch=pitch,vel=vel,time=qfloat(wq)*.75),off=dict(inst=1,pitch=pitch,vel=0,time=qfloat(dq)*.75)))
            history.append(dict(pitch=pitch,velocity=vel,wait_quarters=wq,duration_quarters=dq))
    return dict(name=case['name'],suite=case['suite'],mode=policy,pairs=pairs,flags=flags([p['on']['pitch'] for p in pairs]))

def native_score(model,vocab,cases,unique,path):
    torch.set_num_threads(1);data={policy:[generate(model,c,vocab,policy) for c in (cases if policy=='sample' else unique)] for policy in ('sample','joint','hierarchical')}
    path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));summaries=[]
    for policy,rows in data.items():
        for suite in ('primary80','short30'):
            subset=[r for r in rows if r['suite']==suite]
            summaries.append(dict(policy=policy,suite=suite,n=len(subset),flags={k:sum(r['flags'][k] for r in subset) for k in ('same4','same8','alternating8')}))
    return dict(archive=path.name,sha256=b.t.role.sha(path),summaries=summaries)

def run(model,tensors,batches,seed,callback=None,expected=None):
    torch.set_num_threads(4);torch.manual_seed(seed+333000);opt=torch.optim.AdamW(model.parameters(),lr=.0003);losses=[]
    for step,ids in enumerate(batches):
        model.train();opt.zero_grad(set_to_none=True);v=loss(model,tensors,ids);losses.append(float(v.detach()))
        if expected is not None:assert losses[-1]==expected[step],step
        v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        if callback and (step+1)%200==0:callback(model,opt,step+1,losses)
    return opt,losses

def main():
    records,vocab,tensors,_=b.t.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);draws=json.loads((R/'balanced-exits-v333-draws.json').read_text())
    parents={str(seed):json.loads((R/f'relative-readout-v329-relative-{seed}.json').read_text()) for seed in (17,29)}
    protocol=dict(date='2026-11-26',seeds=[17,29],updates_each=1000,lr=.0003,
        initial_reports={str(seed):b.t.role.sha(R/f'relative-readout-v329-relative-{seed}.json') for seed in (17,29)},draws_sha256=b.t.role.sha(R/'balanced-exits-v333-draws.json'),
        model_sha256=b.t.role.sha(ROOT/'training/action_note_model_v334.py'),implementation_sha256=b.t.role.sha(Path(__file__)),
        design='Adds learned129parameter repeat-vs-change linear head. p(last)=sigmoid(action); p(other)=(1-sigmoid(action))*conditional127pitchsoftmax. All128pitches remain in full marginal. Initial actionweights/bias0; encoder/interval/rhythm initialweights byte-identical to v333controls. No output cap, reroll or pitch repair.',
        objective='Same full normalized pitchNLL+.25(durationCE+waitCE+intervalAuxCE), same1000balanced v333batches, AdamW/dropout stream matched. Repeat target derives only from actual next pitch equality, not cohort metadata. Equivalent to BCE(action)+conditionalCEonchanges; no added repetition penalty.',
        controls='Reuse v333balanced flat models and v329relative parents; not new control updates. Source/native policies jointargmax and hierarchicalargmax separately: latter chooses highest probability repeat/change action then highest conditional pitch, NOT jointMAP. Sampling uses normalized128marginal. Timing remains greedy for both greedy policies.',
        acceptance='Preserve v333 TRAINfit thresholds(exit>=70%,genuine>=90%,backgroundnotworsevs v329parent),DEV correctness/NLL/cohorts and per-suite sample/greedySame8/AB8 vs v329parent. Joint and hierarchical policy reported separately; both-seed reliability required. Wider patterns and listener acceptance needed even on diagnostic pass. No automatic promotion.',
        frozen_before_training=True,installed=False)
    b.t.role.freeze(R/'action-notes-v334-protocol.json',protocol)
    nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[c for c in cases if c['name'] in names];results=[]
    for seed in (17,29):
        rp=R/f'action-notes-v334-seed{seed}.json'
        if rp.exists():
            r=json.loads(rp.read_text());assert r['protocol_sha256']==b.t.role.sha(R/'action-notes-v334-protocol.json');results.append(r);continue
        parent=parents[str(seed)];archive=b.t.ARCHIVE/parent['archive'];assert b.t.role.sha(archive)==parent['archive_sha256']
        with tarfile.open(archive) as tar:initial=load(tar.extractfile('model.safetensors').read())
        model=make(vocab,initial);batches=[r['balanced'] for r in draws[str(seed)]]
        def save(m,o,step,losses):
            save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'seed{seed}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),C/f'seed{seed}-{step}-optimizer.pt');print('TRAIN',seed,step,losses[-1],flush=True)
        opt,losses=run(model,tensors,batches,seed,save);rng=torch.get_rng_state().clone()
        source={policy:score(model,records,tensors,'development',policy) for policy in ('joint','hierarchical')}
        training={policy:score(model,records,tensors,'train',policy) for policy in ('joint','hierarchical')}
        n=native_score(model,vocab,cases,unique,A/f'seed{seed}-native.json.gz')
        replay=make(vocab,initial);ro,_=run(replay,tensors,batches,seed,expected=losses);b.t.role.same_tree(model.state_dict(),replay.state_dict());b.t.role.same_tree(opt.state_dict(),ro.state_dict());assert torch.equal(torch.get_rng_state(),rng)
        weights=C/f'seed{seed}-1000.safetensors';state=C/f'seed{seed}-1000-optimizer.pt';backup=A/f'seed{seed}-model-and-optimizer.tar.gz'
        with tarfile.open(backup,'w:gz') as tar:tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
        controls=json.loads((R/f'balanced-exits-v333-balanced-{seed}.json').read_text());gates={}
        for policy in ('joint','hierarchical'):
            mapped=dict(summaries=[dict(row,policy='greedy' if row['policy']==policy else row['policy']) for row in n['summaries'] if row['policy'] in ('sample',policy)])
            g=b.t.gates(source[policy],mapped,parent['after_source'],parent['after_native']);failures=list(g['failures'])
            for domain in ('old','new'):
                c=training[policy][domain]['16']['cohorts']
                if c['repeat_exit']['correct']/c['repeat_exit']['n']<.7:failures.append(domain+'/TRAIN_exit_below70pct')
                if c['repeat_continue']['correct']/c['repeat_continue']['n']<.9:failures.append(domain+'/TRAIN_continue_below90pct')
                if c['background']['correct']<controls['baseline_train'][domain]['background']['correct']:failures.append(domain+'/TRAIN_background')
            gates[policy]=dict(passes_all=not failures,failures=failures)
        r=dict(seed=seed,protocol_sha256=b.t.role.sha(R/'action-notes-v334-protocol.json'),updates=1000,parameters=sum(p.numel() for p in model.parameters()),losses=losses,source=source,train=training,native=n,gates=gates,
            all_updates_replayed_exactly=True,archive=backup.name,archive_sha256=b.t.role.sha(backup),weights_sha256=b.t.role.sha(weights),optimizer_sha256=b.t.role.sha(state),installed=False)
        b.t.role.write(rp,r);results.append(r);print('DONE',seed,n['summaries'],'GATES',gates,flush=True)
    b.t.role.write(R/'action-notes-v334-training.json',dict(complete=True,candidate_updates=2000,verification_replay_updates=2000,controls_reused_not_new_updates=2000,
        results=[dict(seed=r['seed'],report=f"action-notes-v334-seed{r['seed']}.json") for r in results],installed=False,musicality_verified=False))

if __name__=='__main__':main()
