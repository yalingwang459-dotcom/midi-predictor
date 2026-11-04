#!/usr/bin/env python3
"""Matched direct-event pilot: last-target vs all-causal-source-transitions."""
import sys,json,random,hashlib,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.causal_event_model import CausalEventModel,event_batch
from training.indexed_note_data import IndexedNotes,STYLES
from training.temporal_note_model import features
from training.motif_plan import next_phase
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@torch.inference_mode()
def source_metrics(model,rows):
 model.eval();correct=total=0;nll=0.
 for i in range(0,len(rows),24):
  x,y,mask=event_batch(rows[i:i+24]);lengths=mask.sum(-1);label=y[torch.arange(len(y)),lengths-1,0];logits=model(x)[0];correct+=int((logits.argmax(-1)==label).sum());nll+=float(F.cross_entropy(logits,label,reduction='sum'));total+=len(label)
 return dict(examples=total,pitch_top1=correct/total,pitch_nll=nll/total,scope='Source-history next-pitch accuracy, not musicality.')
@torch.inference_mode()
def generate(model,r):
 model.eval();notes=[tuple(n) for n in r['notes']];timing=[list(t) for t in r['timing']];events=[]
 for _ in range(96):
  z=model(torch.tensor([features(notes,timing,64)]));pitch=int(z[0].argmax());gap=int(z[1][0,:49].argmax());duration=int(z[2][0,1:97].argmax())+1;velocity=min(127,max(1,int(z[3].argmax())*8+4));n=(notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,velocity);timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n);events.append(n)
 return events

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/causal-events-v69';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';meta=json.loads((folder/'manifest.json').read_text());train=IndexedNotes(folder/'train.jsonl',meta['splits']['train']['sha256']);val=IndexedNotes(folder/'validation.jsonl',meta['splits']['validation']['sha256']);assert not {v[1] for v in train.meta}&{v[1] for v in val.meta}
 # New rollout work IDs exclude every prior v67 trajectory work. These are validation,
 # not an untouched test: some have been used in source-pair metrics before.
 used={r['id'] for r in json.loads((ROOT/'training/runs/chroma-path-v67/frozen-roster.json').read_text())};confirmation=[];metric_rows=[];evaluation_ids=[]
 for style in STYLES:
  eligible=[]
  for work in sorted(val.pools[style]):
   ids=val.pools[style][work];metric_rows.append(val.row(ids[len(ids)//2]))
   if work not in used:
    pick=next((i for i in ids if val.meta[i][2]>=8),None)
    if pick is not None:eligible.append((work,pick))
  assert len(eligible)>=4,(style,len(eligible))
  for work,i in sorted(eligible,key=lambda p:hashlib.sha256(p[0].encode()).hexdigest())[:4]:
   row=val.row(i);confirmation.append(dict(id=work,notes=row['note_context'][:16],timing=row['observed_timing'][:16],cohort='first_rollout_confirmation'));evaluation_ids.append(i)
 old=json.loads((ROOT/'training/runs/joint-event-v59/frozen-roster.json').read_text());roster=[dict(id=r['id'],notes=r['notes'],timing=r['timing'],cohort='reused_diagnostic') for r in old]+confirmation
 (out/'frozen-evaluation.json').write_text(json.dumps(dict(roster=roster,confirmation_row_ids=evaluation_ids,source_metric_work_ids=sorted({r['composition_id'] for r in metric_rows})),indent=2));warm=ROOT/'training/runs/expanded-repertoire-v46/42-expanded.pt';state=torch.load(warm,weights_only=True)['model'];audit=load_module('audit',ROOT/'scripts/audit-melodic-stagnation.py');cycle=load_module('cycle',ROOT/'training/path_cycle_audit.py');results=[]
 for arm in ('last_target','all_transitions'):
  torch.manual_seed(69042);model=CausalEventModel(160);model.load_state_dict(state,strict=True);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);rng=random.Random(69042);stream=hashlib.sha256();supervised=0;logs=[];start=time.time();initial=source_metrics(model,metric_rows)
  for step in range(512):
   ids=sum([train.sample(style,8,rng) for style in STYLES],[]);stream.update(json.dumps(ids).encode());x,y,valid=event_batch([train.row(i) for i in ids]);selected=valid.clone()
   if arm=='last_target':selected.zero_();selected[torch.arange(len(x)),valid.sum(-1)-1]=True
   model.train();z=model(x,True);loss=0.
   for j,v in enumerate(z):
    per=F.cross_entropy(v.transpose(1,2),y[:,:,j],reduction='none');per=(per*selected).sum(-1)/selected.sum(-1);loss=loss+(.25 if j==3 else 1)*per.mean()
   supervised+=int(selected.sum());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
   if (step+1)%128==0:
    log=dict(step=step+1,loss=float(loss.detach()),seconds=time.time()-start);logs.append(log);print(json.dumps(dict(arm=arm,**log)),flush=True)
  save_file(model.state_dict(),str(out/(arm+'.safetensors')));metrics=source_metrics(model,metric_rows);cases=[]
  for r in roster:
   events=generate(model,r);cases.append(dict(id=r['id'],cohort=r['cohort'],events=events,metrics=audit.metrics(events),cycles=cycle.block_cycle_summary(r['notes'][-1],events)))
  same24=sum(c['metrics']['same_or_second_run']>=23 and any(len({n[2] for n in c['events'][i:i+24]})==1 for i in range(73)) for c in cases);cycle3=sum(any(x['maximum_cycles']>=3 for x in c['cycles']) for c in cases);result=dict(arm=arm,sample_sha256=stream.hexdigest(),source_transitions_supervised=supervised,initial=initial,final=metrics,summary=audit.aggregate([c['metrics'] for c in cases]),same24_or_longer=same24,cycle3=cycle3,cases=cases,logs=logs);results.append(result);print(json.dumps({k:v for k,v in result.items() if k not in ('cases','logs')}),flush=True)
 assert results[0]['sample_sha256']==results[1]['sample_sha256'];report=dict(updates=1024,source_hashes={s:meta['splits'][s]['sha256'] for s in ('train','validation')},warm_sha256=sha(warm),results=results,source_future_masked=True,retrieval_memory_used=False,confirmation_works=len(confirmation),sealed_test_used=False,installed=False,music_quality_verified=False,scope='Direct causal event task ablation, not new invention of causal modeling. Same sampled windows and updates, different number of supervised transitions. Source-note duplicates across overlapping windows are not independent examples. Greedy one-event inference, no repetition controls; duration/rest bounds same as older note pilots. No listening promotion if long-loop gate fails.');(ROOT/'training/reports/causal-events-v69-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
