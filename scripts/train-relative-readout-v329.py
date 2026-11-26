"""Matched full-objective tuning of absolute vs relative pitch readout."""
import gzip
import importlib.util
import json
import sys
import tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('role',ROOT/'scripts/train-solo-role-v327-v328.py')
role=importlib.util.module_from_spec(sp);sp.loader.exec_module(role)
from training.relative_note_model_v329 import RelativeNoteModel,loss,score
from training.macro_note_model_v324 import note_arrays,qfloat
from training.studio_task_learning import flags
REPORT=ROOT/'training/reports'
ARCHIVE=ROOT/'training/research-archives/relative-readout-v329'
CACHE=Path('/workspace/pretrained-model-cache/relative-readout-v329')
STEPS=500

def setup():
    return role.train.setup()

def make(vocab,mode,cp):
    assert role.sha(Path(cp['weights']))==cp['weight_sha256']
    model=RelativeNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),mode)
    model.load_state_dict(load_file(cp['weights']),strict=True)
    return model

def source_score(model,records,tensors):
    torch.set_num_threads(4)
    out={}
    for domain in ('old','new'):
        out[domain]={}
        for length in (1,2,3,4,8,16):
            ids=[i for i,r in enumerate(records) if r['metadata']['domain']==domain and r['metadata']['split']=='development' and r['metadata']['requested_length']==length]
            item=score(model,tensors,ids);item['cohorts']={}
            for kind in ('background','repeat_continue','repeat_exit'):
                chosen=[i for i in ids if records[i]['metadata']['source_fullhistory_kind']==kind]
                if chosen:item['cohorts'][kind]=score(model,tensors,chosen)
            out[domain][str(length)]=item
    return out

def generate(model,case,vocab,policy):
    history=[]
    for on,off in zip(case['events'][::2],case['events'][1::2]):
        assert on['pitch']==off['pitch'] and off['time']>0
        history.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_quarters=str(Q(str(on['time']))*Q(4,3)) if history else '0',duration_quarters=str(Q(str(off['time']))*Q(4,3))))
    generator=torch.Generator().manual_seed(case['seed']);pairs=[]
    def choose(logit):
        if policy=='greedy':return int(logit.argmax(-1))
        return int(torch.multinomial(logit.softmax(-1)[0],1,generator=generator))
    with torch.inference_mode():
        for _ in range(24):
            p,i,n,l=note_arrays(history)
            h=model.encode(p[None],i[None],n[None],torch.tensor([l]))
            pitch=choose(model.pitch_logits(h,torch.tensor([history[-1]['pitch']])))
            c=h+model.next_pitch(torch.tensor([pitch]));d=choose(model.duration(c.tanh()))
            w=choose(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()))
            duration=vocab['duration_quarters'][d];wait=vocab['wait_quarters'][w];velocity=history[-1]['velocity']
            pairs.append(dict(on=dict(inst=1,pitch=pitch,vel=velocity,time=qfloat(wait)*.75),off=dict(inst=1,pitch=pitch,vel=0,time=qfloat(duration)*.75)))
            history.append(dict(pitch=pitch,velocity=velocity,wait_quarters=wait,duration_quarters=duration))
    return dict(name=case['name'],suite=case['suite'],mode=policy,pairs=pairs,flags=flags([p['on']['pitch'] for p in pairs]))

def native_score(model,vocab,cases,unique,path):
    model.eval();torch.set_num_threads(1)
    output=dict(sample=[generate(model,c,vocab,'sample') for c in cases],greedy=[generate(model,c,vocab,'greedy') for c in unique])
    payload=gzip.compress(json.dumps(output,separators=(',',':')).encode(),mtime=0)
    if path.exists():assert path.read_bytes()==payload
    else:path.write_bytes(payload)
    summaries=[]
    for policy in output:
        for suite in ('primary80','short30'):
            rows=[r for r in output[policy] if r['suite']==suite]
            summaries.append(dict(policy=policy,suite=suite,n=len(rows),flags={k:sum(r['flags'][k] for r in rows) for k in ('same4','same8','alternating8')}))
    return dict(archive=path.name,sha256=role.sha(path),summaries=summaries)

def train_run(model,tensors,batches,seed,callback=None,expected=None):
    torch.set_num_threads(4);torch.manual_seed(seed+329000)
    opt=torch.optim.AdamW(model.parameters(),lr=.0001);losses=[]
    for step,ids in enumerate(batches):
        model.train();opt.zero_grad(set_to_none=True);value=loss(model,tensors,ids)
        losses.append(float(value.detach()))
        if expected is not None:assert losses[-1]==expected[step],step
        value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        if callback and (step+1)%100==0:callback(model,opt,step+1,losses)
    return opt,losses

def gates(source,native,reference_source,reference_native):
    failures=[]
    for d in ('old','new'):
        for l in ('1','2','16'):
            a,b=source[d][l],reference_source[d][l]
            if a['correct']<b['correct']:failures.append(d+'/L'+l+'/correct')
            if a['pitch_nll']>b['pitch_nll']+1e-7:failures.append(d+'/L'+l+'/NLL')
    for kind,b in reference_source['old']['16']['cohorts'].items():
        if source['old']['16']['cohorts'][kind]['correct']<b['correct']:failures.append('old/L16/'+kind)
    for a,b in zip(native['summaries'],reference_native['summaries']):
        assert (a['policy'],a['suite'],a['n'])==(b['policy'],b['suite'],b['n'])
        for key in ('same8','alternating8'):
            if a['flags'][key]>b['flags'][key]:failures.append(a['policy']+'/'+a['suite']+'/'+key)
    return dict(passes_no_regression=not failures,failures=failures)

def main():
    records,vocab,tensors,_=setup();ARCHIVE.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    parent_runs=json.loads((REPORT/'macro-model-v324-training.json').read_text())['results']
    parents={r['seed']:r['checkpoints'][-1] for r in parent_runs if r['label']!='diagnostic'}
    draws=json.loads((REPORT/'macro-model-v324-draws.json').read_text())
    batches={str(seed):draws[str(seed)][:STEPS] for seed in (17,29)}
    role.freeze(REPORT/'relative-readout-v329-draws.json',batches)
    native_protocol=json.loads((REPORT/'macro-native-v325-protocol.json').read_text());cases=native_protocol['cases'];names=set(native_protocol['greedy_unique_case_names']);unique=[c for c in cases if c['name'] in names]
    protocol=dict(date='2026-11-26',seeds=[17,29],arms=['absolute','relative'],updates_each=STEPS,parents=parents,
        frozen_before_candidate_metrics_and_training=True,lr=.0001,batch=72,
        objective='Both arms: pitchCE+.25(durationCE+waitCE+intervalAuxCE), all originally trainable parameters. Relative interval head receives main pitch loss as well as auxiliary loss; absolute pitch head is unused in relative mode. No model-capacity/information-invariance claim.',
        readout='Absolute arm uses128pitchhead; relative arm gathers128 valid interval bins from255intervalhead based only on last observed pitch, renormalized over all MIDI0..127. Same-note interval0 always available, no interval caps, repeat bans, rerolls, pitch replacement or rhythm repair. Past absolute pitch embeddings remain, so not transposition invariant.',
        data='Same first500 v324 TRAIN-only balanced72 batches per seed. Existing mixed-role corpus only, no Cavallini in this head-isolation trial. No new corpus or fresh final holdout.',
        initialization='Both start same-seed v324 weights including pretrained auxiliary interval head, fresh optimizer/dropout RNG same. Initial untuned source/native metrics measured for both arms before their updates, to separate decoder change from training.',
        evaluation='Same110sample/55uniquegreedy cases x24notes, P then D then G; all DEV lengths/cohorts. No DEV-based checkpoint selection. Both seeds need source correctness/NLL/cohort and sampled/greedy Same8/AB8 no regression vs absolute parent, plus relative vs matched absolute control reported. Gates are diagnostics only; never automatic Studio promotion.',
        model_sha256=role.sha(ROOT/'training/relative_note_model_v329.py'),base_model_sha256=role.sha(ROOT/'training/macro_note_model_v324.py'),
        implementation_sha256=role.sha(Path(__file__)),draws_sha256=role.sha(REPORT/'relative-readout-v329-draws.json'),dataset_sha256=role.sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'),
        vocabulary_sha256=role.sha(ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json'),native_protocol_sha256=role.sha(REPORT/'macro-native-v325-protocol.json'),installed=False)
    role.freeze(REPORT/'relative-readout-v329-protocol.json',protocol);results=[]
    for seed in (17,29):
        for mode in ('absolute','relative'):
            label=f'{mode}-{seed}';result_path=REPORT/f'relative-readout-v329-{label}.json'
            if result_path.exists():
                result=json.loads(result_path.read_text());assert result['protocol_sha256']==role.sha(REPORT/'relative-readout-v329-protocol.json');results.append(result);continue
            model=make(vocab,mode,parents[seed])
            before_source=source_score(model,records,tensors)
            before_native=native_score(model,vocab,cases,unique,ARCHIVE/(label+'-before-native.json.gz'))
            print('BASELINE',label,before_native['summaries'],flush=True)
            def save(m,o,step,losses):
                save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(CACHE/f'{label}-{step}.safetensors'))
                torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),CACHE/f'{label}-{step}-optimizer.pt')
                print('TRAIN',label,step,losses[-1],flush=True)
            opt,losses=train_run(model,tensors,batches[str(seed)],seed,save)
            rng=torch.get_rng_state().clone();weights=CACHE/f'{label}-{STEPS}.safetensors';state=CACHE/f'{label}-{STEPS}-optimizer.pt'
            after_source=source_score(model,records,tensors)
            after_native=native_score(model,vocab,cases,unique,ARCHIVE/(label+'-after-native.json.gz'))
            replay=make(vocab,mode,parents[seed]);ro,_=train_run(replay,tensors,batches[str(seed)],seed,expected=losses)
            role.same_tree(model.state_dict(),replay.state_dict());role.same_tree(opt.state_dict(),ro.state_dict());assert torch.equal(torch.get_rng_state(),rng)
            archive=ARCHIVE/(label+'-model-and-optimizer.tar.gz')
            with tarfile.open(archive,'w:gz') as tar:tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
            result=dict(label=label,mode=mode,seed=seed,protocol_sha256=role.sha(REPORT/'relative-readout-v329-protocol.json'),updates=STEPS,losses=losses,
                before_source=before_source,before_native=before_native,after_source=after_source,after_native=after_native,
                all_updates_replayed_exactly=True,archive=archive.name,archive_sha256=role.sha(archive),weights_sha256=role.sha(weights),optimizer_sha256=role.sha(state),installed=False)
            role.write(result_path,result);results.append(result);print('DONE',label,after_native['summaries'],flush=True)
    comparisons=[]
    for seed in (17,29):
        absolute=next(r for r in results if r['seed']==seed and r['mode']=='absolute');relative=next(r for r in results if r['seed']==seed and r['mode']=='relative')
        comparisons.append(dict(seed=seed,absolute_vs_parent=gates(absolute['after_source'],absolute['after_native'],absolute['before_source'],absolute['before_native']),
            relative_initial_vs_parent=gates(relative['before_source'],relative['before_native'],absolute['before_source'],absolute['before_native']),
            relative_vs_parent=gates(relative['after_source'],relative['after_native'],absolute['before_source'],absolute['before_native']),
            relative_vs_matched_control=gates(relative['after_source'],relative['after_native'],absolute['after_source'],absolute['after_native'])))
    role.write(REPORT/'relative-readout-v329-training.json',dict(complete=True,actual_candidate_updates=2000,verification_replay_updates=2000,
        results=[dict(label=r['label'],report=f"relative-readout-v329-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))

if __name__=='__main__':main()
