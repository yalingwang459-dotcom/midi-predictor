#!/usr/bin/env python3
"""Learn observed continuation over replaying the previous source path; no guard."""
import sys,json,gzip,hashlib,random,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from training.source_path_model import SourcePathModel,encode_events,realize_path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def longest(v):
 best=run=0;prior=object()
 for x in v:run=run+1 if x==prior else 1;best=max(best,run);prior=x
 return best
@torch.inference_mode()
def evaluate(model,memory,roster):
 model.eval();db=torch.cat([model.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)]);cases=[]
 for r in roster:
  notes=[tuple(n) for n in r['notes']];events=[];paths=[];shapes=[]
  while len(events)<96:
   query=model.embed([encode_events(notes[-64:],notes[-1][2])],'context');scores=(query@db.T)[0]
   for k in torch.argsort(scores,descending=True).tolist():
    item=memory[k];path=realize_path(notes,item['context'],item['future'])
    if path is not None:break
   else:raise ValueError('No valid path')
   paths.append(k);shapes.append(tuple((b[2]-a[2],b[0]-a[0]-a[3],b[3]) for a,b in zip([notes[-1]]+path,path)));notes.extend(path);events.extend(path)
  assert len(events)==96 and all(0<=n[2]<=127 and 1<=n[3]<=96 for n in events);assert all(b[0]>=a[0]+a[3] for a,b in zip(notes,notes[1:]));same=[n[2] for n in events];cases.append(dict(id=r['id'],events=events,paths=paths,same_pitch_run=longest(same),same_duration_run=longest([n[3] for n in events]),same_path_run=longest(paths),same_shape_run=longest(shapes)))
 return dict(cases=cases,same24=sum(c['same_pitch_run']>=24 for c in cases),path3=sum(c['same_path_run']>=3 for c in cases),shape3=sum(c['same_shape_run']>=3 for c in cases),summary={k:dict(median=float(torch.tensor([c[k] for c in cases],dtype=torch.float).median()),maximum=max(c[k] for c in cases)) for k in ('same_pitch_run','same_duration_run','same_path_run','same_shape_run')})
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/path-transitions-v63';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';manifest=json.loads((folder/'manifest.json').read_text());p=folder/'train.jsonl';assert digest(p)==manifest['splits']['train']['sha256'];pools={}
 with p.open() as f:
  for line in f:
   r=json.loads(line);ns=r['note_context']+[r['note_target']]
   if len(ns)<17:continue
   assert all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:]))
   pools.setdefault(r['style'],{}).setdefault(r['composition_id'],[]).append(r)
 frozen=json.loads((ROOT/'training/runs/source-path-v61/frozen-inputs.json').read_text());memory=frozen['memory'];roster=frozen['roster'];(out/'frozen-evaluation.json').write_text(json.dumps(roster,indent=2));warm=ROOT/'training/weights/research/source-path-v61.safetensors';state=load_file(str(warm));results=[]
 for arm in ('continued_contrastive','learned_transition'):
  torch.manual_seed(63042);model=SourcePathModel();model.load_state_dict(state);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);rng=random.Random(63042);sha=hashlib.sha256();start=time.time();mask_total=0;neg_total=0
  for step in range(384):
   contexts=[];futures=[];replays=[];masks=[]
   for style,g in sorted(pools.items()):
    for work in rng.sample(sorted(g),16):
     r=rng.choice(g[work]);ns=r['note_context']+[r['note_target']];cut=rng.randint(9,len(ns)-8);past=ns[:cut];future=ns[cut:cut+8];context=past[-rng.choice((1,3,8,16,32,64)):];negative=realize_path(past,past[:-8],past[-8:]);positive=encode_events(future,past[-1][2],past[-1]);negative_features=positive if negative is None else encode_events(negative,past[-1][2],past[-1]);mask=negative is not None and negative_features!=positive
     sha.update(json.dumps([work,ns,cut,len(context)]).encode());contexts.append(encode_events(context,past[-1][2]));futures.append(positive);replays.append(negative_features);masks.append(mask)
   model.train();c=model.embed(contexts,'context');f=model.embed(futures,'future');logits=c@f.T/.1;labels=torch.arange(len(c));loss=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
   if arm=='learned_transition':
    neg=model.embed(replays,'future');mask=torch.tensor(masks);margin=.2-((c*f).sum(-1)-(c*neg).sum(-1));loss=loss+.5*F.relu(margin[mask]).mean() if mask.any() else loss
   mask_total+=sum(not m for m in masks);neg_total+=sum(masks);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
   if (step+1)%96==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  save_file(model.state_dict(),str(out/(arm+'.safetensors')));result=evaluate(model,memory,roster);results.append(dict(arm=arm,sample_sha256=sha.hexdigest(),eligible_replay_preferences=neg_total,exact_or_invalid_replay_masks=mask_total,**result));print(json.dumps(dict(arm=arm,same24=result['same24'],path3=result['path3'],shape3=result['shape3'],summary=result['summary'])),flush=True)
 assert results[0]['sample_sha256']==results[1]['sample_sha256'];report=dict(updates=768,warm_sha256=digest(warm),memory_changed=False,inference_repeat_penalties=False,results=results,installed=False,music_quality_verified=False,scope='Source-observed continuation preference over replay candidate, not a claim that all musical repetition is bad. Exact matching replay positives masked. Reused49validation prompts; no independent aesthetic confirmation. Source retrieval horizon8; query64 for both arms.')
 (ROOT/'training/reports/path-transitions-v63-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
