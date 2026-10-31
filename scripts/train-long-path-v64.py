#!/usr/bin/env python3
"""Factorial retrieval baseline: trained horizon8/32 x memory horizon8/32."""
import sys,json,random,hashlib,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from training.source_path_model import SourcePathModel,encode_events,realize_path
ROOT=Path(__file__).resolve().parents[1]
def longest(v):
 best=run=0;prior=object()
 for x in v:run=run+1 if x==prior else 1;best=max(best,run);prior=x
 return best
@torch.inference_mode()
def evaluate(m,memory,roster,horizon):
 m.eval();db=torch.cat([m.embed([encode_events(r['future'][:horizon],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)]);cases=[]
 for r in roster:
  notes=[tuple(n) for n in r['notes']];events=[];selected=[]
  while len(events)<96:
   q=m.embed([encode_events(notes[-64:],notes[-1][2])],'context');scores=(q@db.T)[0]
   for k in torch.argsort(scores,descending=True).tolist():
    src=memory[k];path=realize_path(notes,src['context'],src['future'][:horizon])
    if path is not None:break
   else:raise ValueError('No valid source path')
   selected.append(k);events.extend(path);notes.extend(path)
  events=events[:96];assert len(events)==96 and all(0<=n[2]<=127 and 1<=n[3]<=96 for n in events);assert all(b[0]>=a[0]+a[3] for a,b in zip(notes,notes[1:]));pitch=[n[2] for n in events];patterns=[tuple((b[2]-a[2],b[0]-a[0]-a[3],b[3]) for a,b in zip(events[i:i+8],events[i+1:i+9])) for i in range(0,88,8)];same_or_second=run=0
  for a,b in zip(pitch,pitch[1:]):run=run+1 if abs(b-a)<=2 else 0;same_or_second=max(same_or_second,run)
  cases.append(dict(id=r['id'],events=events,paths=selected,same_pitch_run=longest(pitch),same_duration_run=longest([n[3] for n in events]),same_path_run=longest(selected),repeated_eight_transition_shape_run=longest(patterns),same_or_second_run=same_or_second,unique_pitches=len(set(pitch)),unique_durations=len({n[3] for n in events})))
 keys=('same_pitch_run','same_duration_run','same_path_run','repeated_eight_transition_shape_run','same_or_second_run','unique_pitches','unique_durations')
 return dict(horizon=horizon,same24=sum(c['same_pitch_run']>=24 for c in cases),repeated_eight_shape3=sum(c['repeated_eight_transition_shape_run']>=3 for c in cases),summary={k:dict(median=float(torch.tensor([c[k] for c in cases],dtype=torch.float).median()),maximum=max(c[k] for c in cases)) for k in keys},cases=cases)
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/long-path-v64';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';meta=json.loads((folder/'manifest.json').read_text());p=folder/'train.jsonl';assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['splits']['train']['sha256'];pools={}
 with p.open() as f:
  for line in f:
   r=json.loads(line);ns=r['note_context']+[r['note_target']]
   if len(ns)<40:continue
   assert all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:]));pools.setdefault(r['style'],{}).setdefault(r['composition_id'],[]).append(r)
 memory=[]
 for style,g in sorted(pools.items()):
  for work,rows in sorted(g.items()):
   for r in sorted(rows,key=lambda r:hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest())[:2]:
    ns=r['note_context']+[r['note_target']];memory.append(dict(work=work,style=style,context=ns[:-32],future=ns[-32:]))
 roster=json.loads((ROOT/'training/runs/source-path-v61/frozen-inputs.json').read_text())['roster'];(out/'frozen-inputs.json').write_text(json.dumps(dict(memory=memory,roster=roster),indent=2));state=load_file(str(ROOT/'training/weights/research/source-path-v61.safetensors'));results=[]
 for horizon in (8,32):
  torch.manual_seed(64042);rng=random.Random(64042);m=SourcePathModel();m.load_state_dict(state);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);sha=hashlib.sha256();start=time.time()
  for step in range(384):
   cs=[];fs=[]
   for style,g in sorted(pools.items()):
    for work in rng.sample(sorted(g),16):
     r=rng.choice(g[work]);ns=r['note_context']+[r['note_target']];cut=rng.randint(8,len(ns)-32);past=ns[max(0,cut-rng.choice((1,3,8,16,32))):cut];future=ns[cut:cut+horizon];cs.append(encode_events(past,past[-1][2]));fs.append(encode_events(future,past[-1][2],past[-1]));sha.update(json.dumps([work,ns,cut,len(past)]).encode())
   m.train();c=m.embed(cs,'context');f=m.embed(fs,'future');z=c@f.T/.1;labels=torch.arange(len(c));loss=(F.cross_entropy(z,labels)+F.cross_entropy(z.T,labels))/2;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%96==0:print(json.dumps(dict(train_horizon=horizon,step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  save_file(m.state_dict(),str(out/f'horizon{horizon}.safetensors'))
  for memory_horizon in (8,32):
   result=evaluate(m,memory,roster,memory_horizon);results.append(dict(train_horizon=horizon,sample_sha256=sha.hexdigest(),**result));print(json.dumps({k:v for k,v in results[-1].items() if k!='cases'}),flush=True)
 assert len({r['sample_sha256'] for r in results})==1
 report=dict(updates=768,training_works_by_style={s:len(g) for s,g in pools.items()},memory_size=len(memory),memory_training_only=True,results=results,installed=False,music_quality_verified=False,scope='Factorial exploratory source-retrieval study on reused49validation contexts. Source path length is an explicit algorithm change; do not attribute source-copy coherence to learning alone. Eight-transition normalized subpatterns measured across all horizons, no repeat cap or score correction. Future32 means32note path, not guaranteed formal musical phrase.')
 (ROOT/'training/reports/long-path-v64-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
