#!/usr/bin/env python3
"""Primary semi-Markov predictor pilot against matched one-note greedy control."""
import hashlib,importlib.util,json,math,random,sys,time
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.indexed_note_data import IndexedNotes,STYLES
from training.capacity_note_model import CapacityNoteModel
from training.motif_plan import MotifPlanModel,length_nll,seed_length,suggest,next_phase
from training.temporal_note_model import features
from training.native_note_records import unpack_record
from training.trajectory_diagnostics import trajectory_pattern_summary
ROOT=Path(__file__).resolve().parent.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make_batch(rows,rng):
 xs=[];period=[];total=[];reference=[];exits=[];inside=[];has_inside=[];y=[]
 for r in rows:
  p=r['period'];seed=seed_length(p);ns=r['note_context'];timing=r['observed_timing'];v=rng.random();limit=seed if v<.25 else seed+4 if v<.5 else 64;motif=[n[2] for n in ns[-seed:][:p]];ref=motif[r['total_length']%p];delta=r['jump']-127 if r['jump']<127 else r['jump']-126
  xs.append(features(ns[-limit:],timing[-limit:],64));period.append(p);total.append(r['total_length']);reference.append(ref);exits.append([ref+delta,*r['exit']]);inside.append(r['inside'] or [0,ns[-1][3],min(15,ns[-1][4]//8)]);has_inside.append(r['inside'] is not None);target=r['immediate_target'];y.append([target[2]-ns[-1][2]+127,max(0,target[0]-ns[-1][0]-ns[-1][3]),target[3],min(15,target[4]//8)])
 return tuple(torch.tensor(v) for v in (xs,period,total,reference,exits,inside,has_inside,y))

@torch.inference_mode()
def rollout(m,notes,timing,planned):
 notes=list(notes);timing=[list(t) for t in timing];events=[];labels=[];state=None;plans=[]
 for _ in range(24):
  if planned:n,state=suggest(m,notes,timing,state);plans.append(dict(period=state['period'],age=state['observed_age'],length=state['plan']['total_length']))
  else:
   z=m(torch.tensor([features(notes,timing,64)]));pitch=notes[-1][2]+int(z[0].argmax())-127;gap=int(z[1][0,:49].argmax());dur=1+int(z[2][0,1:97].argmax());vel=min(127,int(z[3].argmax())*8+4);n=(notes[-1][0]+notes[-1][3]+gap,0,pitch,dur,vel)
  gap=max(0,n[0]-notes[-1][0]-notes[-1][3]);labels.append([n[2]-notes[-1][2]+127,gap,n[3],n[4]//8]);timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n);events.append(n)
 return dict(events=events,pattern=trajectory_pattern_summary(labels),plans=plans)

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/motif-plan-v55';out.mkdir(exist_ok=False);folder=ROOT/'training/data/motif-plans-personal-v54';meta=json.loads((folder/'manifest.json').read_text());train=IndexedNotes(folder/'train.jsonl',meta['splits']['train']['sha256']);val=IndexedNotes(folder/'validation.jsonl',meta['splits']['validation']['sha256']);pools={s:{p:defaultdict(list) for p in range(1,5)} for s in STYLES}
 for i in range(len(train)):
  r=train.row(i);pools[r['style']][r['period']][r['composition_id']].append(i)
 for s in STYLES:pools[s]={p:dict(v) for p,v in pools[s].items() if v}
 # Freeze target selection from source metadata before the first model query.
 valid=[];bins=defaultdict(list)
 for i in range(len(val)):
  r=val.row(i);bins[r['style'],r['period']].append((sha_text(r['composition_id']+':'+str(r['source_episode_end_tick'])+':'+str(r['period'])),i))
 for key in sorted(bins):valid.extend(i for _,i in sorted(bins[key])[:128])
 roster=dict(validation_episode_indices=valid,cold_start_pitches=list(range(36,85)),cold_start_meters=[14,2]);(out/'frozen-roster.json').write_text(json.dumps(roster,indent=2)+'\n')
 cp=ROOT/'training/runs/expanded-repertoire-v46/42-expanded.pt';state=torch.load(cp,weights_only=True);results=[]
 for arm in ('control','planned'):
  torch.manual_seed(42);m=CapacityNoteModel(160) if arm=='control' else MotifPlanModel(state['model'])
  if arm=='control':m.load_state_dict(state['model'],strict=True)
  opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);rng=random.Random(155042);logs=[];sample_digest=hashlib.sha256();start=time.perf_counter()
  for step in range(512):
   ids=[]
   for style in STYLES:
    periods=sorted(pools[style])
    for j in range(32):
     group_pool=pools[style][periods[j%len(periods)]];group=rng.choice(sorted(group_pool));ids.append(rng.choice(group_pool[group]))
   sample_digest.update(json.dumps(ids).encode());rows=[train.row(i) for i in ids];x,p,total,ref,ex,ins,mask,y=make_batch(rows,rng);m.train()
   if arm=='control':
    z=m(x);loss=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1))
   else:
    z=m(x,p);ln=length_nll(z['location'],z['scale'],total,p).mean();jump=F.cross_entropy(m.exit_logits(z['hidden'],total,ref),ex[:,0]);loss=ln+jump+.25*sum(F.cross_entropy(a,ex[:,j]) for j,a in enumerate(z['exit'],1))
    if mask.any():loss=loss+.25*sum(F.cross_entropy(a[mask],ins[mask,j]) for j,a in enumerate(z['inside']))
   lr=1e-4*(.2+.8*.5*(1+math.cos(math.pi*step/511)))
   for g in opt.param_groups:g['lr']=lr
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%128==0:
    entry=dict(step=step+1,loss=float(loss.detach()),seconds=time.perf_counter()-start);logs.append(entry);print(json.dumps(dict(arm=arm,**entry)),flush=True)
  path=out/(arm+'.pt');torch.save(dict(model=m.state_dict(),arm=arm,seed=42,updates=512,initial_sha256=sha(cp),protocol_sha256=sha(ROOT/'training/MOTIF-PLAN-SOLUTION-V55.md')),path);m.eval();source=[]
  for i in valid:
   r=val.row(i);x,p,total,ref,ex,ins,mask,y=make_batch([r],random.Random(0))
   if arm=='planned':
    with torch.inference_mode():
     z=m(x,p);pred=int(torch.round(z['location'][0]));source.append(dict(period=int(p[0]),true_length=int(total[0]),predicted_length=pred,length_nll=float(length_nll(z['location'],z['scale'],total,p)[0])))
  # Reuse exact source-fixed validation targets from earlier studies; no selecting outputs.
  from training.native_history_experiment import NativeIndex
  old=ROOT/'training/data/repertoire-cleared-personal-v45';om=json.loads((old/'manifest.json').read_text());ov=IndexedNotes(old/'validation.jsonl',om['files']['validation.jsonl']);native=ROOT/'training/data/native-history-personal-v51';nm=json.loads((native/'manifest.json').read_text());nv=NativeIndex(native/'validation.jsonl',nm['splits']['validation']['sha256']);cases=[]
  for c in json.loads((ROOT/'training/runs/expanded-repertoire-v46/frozen-prompts.json').read_text()):
   row=ov.row(c['index']);ns,target=unpack_record(row);cases.append(dict(id='v46:'+c['composition'],result=rollout(m,ns,row['observed_timing'],arm=='planned')))
  for c in json.loads((ROOT/'training/runs/restored-history-v52/frozen-evaluation.json').read_text())['extended_rollouts']:
   row=nv.row(c['index']);ns,target=unpack_record(row);cases.append(dict(id='v52:'+c['composition'],result=rollout(m,ns,row['observed_timing'],arm=='planned')))
  for meter in (14,2):
   for pitch in range(36,85):cases.append(dict(id=f'cold:{meter}:{pitch}',result=rollout(m,[(0,0,pitch,24,80)],[[meter,0]],arm=='planned')))
  item=dict(arm=arm,checkpoint_sha256=sha(path),sample_digest=sample_digest.hexdigest(),source_length_metrics=source,cases=cases,logs=logs);results.append(item);(out/'partial-evaluation.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(dict(stage='evaluated',arm=arm,same24=sum(v['result']['pattern']['attack_order']['same_pitch']==24 for v in cases),alternating24=sum(v['result']['pattern']['attack_order']['alternating_pitch']==24 for v in cases))),flush=True)
 assert results[0]['sample_digest']==results[1]['sample_digest'];report=dict(results=results,predictor_optimizer_updates=1024,matched_source_sampling=True,protocol_sha256=sha(ROOT/'training/MOTIF-PLAN-SOLUTION-V55.md'),installed_in_desktop=False,music_quality_verified=False,new_test_sealed=True)
 (ROOT/'training/reports/motif-plan-v55-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
def sha_text(text):return hashlib.sha256(text.encode()).hexdigest()
if __name__=='__main__':main()
