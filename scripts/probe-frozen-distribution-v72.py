#!/usr/bin/env python3
"""Frozen model: genuine-source context use and decoder-mode interventions."""
import sys,json,hashlib,math,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from training.causal_event_model import CausalEventModel
from training.decoder_probe import event_choices
from training.temporal_note_model import features
from training.indexed_note_data import IndexedNotes,STYLES
from training.motif_plan import next_phase
from training.path_cycle_audit import block_cycle_summary
ROOT=Path(__file__).resolve().parents[1]
def load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@torch.inference_mode()
def context_probe(model,rows):
 result={};reference=[]
 for mode in ('full','last16','last1','reverse_earlier_pitches'):
  correct=0;nll=0.;count=0;kl=0.;changed=0
  for i,r in enumerate(rows):
   notes=[tuple(n) for n in r['note_context']];timing=[list(t) for t in r['observed_timing']];target=r['note_target'][2]
   if mode=='last16':notes=notes[-16:];timing=timing[-16:]
   elif mode=='last1':notes=notes[-1:];timing=timing[-1:]
   elif mode=='reverse_earlier_pitches':
    pitches=[n[2] for n in notes[:-1]][::-1];notes=[(n[0],n[1],p,n[3],n[4]) for n,p in zip(notes[:-1],pitches)]+notes[-1:]
   logits=model(torch.tensor([features(notes,timing,64)]))[0][0];logprob=F.log_softmax(logits,dim=-1);prob=logprob.exp();prediction=int(logits.argmax());correct+=int(prediction==target);nll+=float(-logprob[target]);count+=1
   if mode=='full':reference.append(logprob)
   else:kl+=float((reference[i].exp()*(reference[i]-logprob)).sum());changed+=int(int(reference[i].argmax())!=prediction)
  result[mode]=dict(examples=count,source_target_probe_top1=correct/count,source_target_probe_nll=nll/count,mean_kl_from_full=kl/count,predictions_changed_fraction=changed/count,scope='Full/suffix source histories have genuine unchanged targets. Reversed pitches are an artificial intervention: original target is NOT claimed to be expert truth for that edited melody.')
 return result
@torch.inference_mode()
def rollout(model,r,policy,seed):
 notes=[tuple(n) for n in r['notes']];timing=[list(t) for t in r['timing']];events=[];stats=[];g=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{seed}:{r["id"]}'.encode()).digest()[:8],'little')%(2**63-1))
 for _ in range(96):
  outputs=model(torch.tensor([features(notes,timing,64)]));p=F.softmax(outputs[0][0],dim=-1);pitch,gap,duration,vel=event_choices(outputs,policy,g);stats.append(dict(repeat_probability=float(p[notes[-1][2]]),entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),pitch_nll=float(-p[pitch].clamp_min(1e-30).log())));n=(notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,vel);assert 0<=pitch<=127 and 1<=duration<=96 and 0<=gap<=48;timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n);events.append(n)
 return events,stats

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/frozen-distribution-v72';out.mkdir(exist_ok=False);meta=json.loads((ROOT/'training/weights/research/direct-contiguous-v71.json').read_text());filename='direct-contiguous-v71-epoch2.safetensors';weights=ROOT/'training/weights/research'/filename;assert hashlib.sha256(weights.read_bytes()).hexdigest()==meta['files'][filename]['sha256'];model=CausalEventModel(160);model.load_state_dict(load_file(str(weights)));model.eval();source=ROOT/'training/data/native-history-personal-v51';manifest=json.loads((source/'manifest.json').read_text());val=IndexedNotes(source/'validation.jsonl',manifest['splits']['validation']['sha256']);rows=[]
 for style in STYLES:
  for work in sorted(val.pools[style]):
   ids=val.pools[style][work];rows.append(val.row(ids[len(ids)//2]))
 roster=json.loads((ROOT/'training/runs/causal-events-v69/frozen-evaluation.json').read_text())['roster'];(out/'frozen-design.json').write_text(json.dumps(dict(policies=['greedy','pitch_sample','event_sample'],stochastic_seeds=[0,1,2],roster_ids=[r['id'] for r in roster],steps=96,weight_sha256=meta['files'][filename]['sha256']),indent=2));audit=load_module('audit',ROOT/'scripts/audit-melodic-stagnation.py');probe=context_probe(model,rows);print(json.dumps(dict(context_probe=probe)),flush=True);results=[];frozen=json.loads((ROOT/'training/reports/contiguous-events-v71-training.json').read_text());frozen_cases={c['id']:c['events'] for c in frozen['cases']}
 for policy in ('greedy','pitch_sample','event_sample'):
  for seed in ((0,) if policy=='greedy' else (0,1,2)):
   start=time.time();cases=[]
   for r in roster:
    events,stats=rollout(model,r,policy,seed)
    if policy=='greedy':assert [list(n) for n in events]==frozen_cases[r['id']]
    leaps=[abs(b[2]-a[2]) for a,b in zip(events,events[1:])];same=any(len({n[2] for n in events[i:i+24]})==1 for i in range(73));cases.append(dict(id=r['id'],cohort=r['cohort'],events=events,metrics=audit.metrics(events),cycles=block_cycle_summary(r['notes'][-1],events),same24=same,large_leap_fraction=sum(v>12 for v in leaps)/len(leaps),mean_repeat_probability=sum(s['repeat_probability'] for s in stats)/96,mean_entropy=sum(s['entropy'] for s in stats)/96,mean_pitch_nll=sum(s['pitch_nll'] for s in stats)/96))
   result=dict(policy=policy,seed=seed,cases=cases,same24=sum(c['same24'] for c in cases),cycle3=sum(any(v['maximum_cycles']>=3 for v in c['cycles']) for c in cases),summary=audit.aggregate([c['metrics'] for c in cases]),large_leap_fraction=sum(c['large_leap_fraction'] for c in cases)/len(cases),mean_repeat_probability=sum(c['mean_repeat_probability'] for c in cases)/len(cases),seconds=time.time()-start);results.append(result);print(json.dumps({k:v for k,v in result.items() if k!='cases'}),flush=True);(out/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
 report=dict(optimizer_updates=0,weights_unchanged=True,weight_sha256=meta['files'][filename]['sha256'],context_probe=probe,results=results,installed=False,music_quality_verified=False,scope='Explicit decoding intervention at temperature1, no topk/topp, repetition penalty, musical pitch exclusion or pitch retuning. Same legal duration/rest domains as greedy. Loop reduction by stochastic decoding is NOT a learned repair or musicality proof. All fixed seeds reported; no seed selection, no preview or promotion. Reused validation trajectories; no sealed test access.');(ROOT/'training/reports/frozen-distribution-v72-probe.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
