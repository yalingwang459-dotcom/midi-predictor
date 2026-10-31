#!/usr/bin/env python3
"""Matched source-only test: preserve candidate beginning as well as its end."""
import sys,json,random,hashlib,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from training.source_path_model import SourcePathModel,encode_events
from training.boundary_path_model import BoundaryPathModel
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@torch.inference_mode()
def paired(m,pools):
 m.eval();items=[]
 for style,g in sorted(pools.items()):
  for work,rows in sorted(g.items()):
   r=rows[0];ns=r['note_context']+[r['note_target']];items.append(dict(work=work,context=ns[:-32],future=ns[-32:]))
 c=torch.cat([m.embed([encode_events(r['context'][-32:],r['context'][-1][2]) for r in items[i:i+64]],'context') for i in range(0,len(items),64)]);f=torch.cat([m.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in items[i:i+64]],'future') for i in range(0,len(items),64)]);z=c@f.T;rank=(z>=z.diag()[:,None]).sum(-1);labels=torch.arange(len(items));return dict(works=len(items),top1=float((z.argmax(-1)==labels).float().mean()),shuffled_top1=float(((torch.roll(c,1,0)@f.T).argmax(-1)==labels).float().mean()),mean_reciprocal_rank=float((1/rank.float()).mean()),scope='True source continuation matching, not musical quality or next-note accuracy.')
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/boundary-path-v65';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';meta=json.loads((folder/'manifest.json').read_text());pools={};ids={}
 for split in ('train','validation'):
  p=folder/(split+'.jsonl');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['splits'][split]['sha256'];pool={}
  with p.open() as f:
   for line in f:
    r=json.loads(line);ns=r['note_context']+[r['note_target']]
    if len(ns)<40:continue
    assert all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:]));pool.setdefault(r['style'],{}).setdefault(r['composition_id'],[]).append(r)
  pools[split]=pool;ids[split]={w for g in pool.values() for w in g}
 assert not ids['train']&ids['validation'];frozen=json.loads((ROOT/'training/runs/long-path-v64/frozen-inputs.json').read_text());memory=frozen['memory'];roster=frozen['roster'];(out/'frozen-roster.json').write_text(json.dumps(roster,indent=2));warm=ROOT/'training/weights/research/long-path-v64.safetensors';state=load_file(str(warm));evaluator=module('v64',ROOT/'scripts/train-long-path-v64.py');results=[]
 for arm in ('continued_forward','both_ends'):
  torch.manual_seed(65042);m=SourcePathModel() if arm=='continued_forward' else BoundaryPathModel(state)
  if arm=='continued_forward':m.load_state_dict(state)
  opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);rng=random.Random(65042);sha=hashlib.sha256();start=time.time()
  for step in range(384):
   cs=[];fs=[]
   for style,g in sorted(pools['train'].items()):
    for work in rng.sample(sorted(g),16):
     r=rng.choice(g[work]);ns=r['note_context']+[r['note_target']];cut=rng.randint(8,len(ns)-32);past=ns[max(0,cut-rng.choice((1,3,8,16,32))):cut];future=ns[cut:cut+32];cs.append(encode_events(past,past[-1][2]));fs.append(encode_events(future,past[-1][2],past[-1]));sha.update(json.dumps([work,ns,cut,len(past)]).encode())
   m.train();c=m.embed(cs,'context');f=m.embed(fs,'future');z=c@f.T/.1;labels=torch.arange(len(c));loss=(F.cross_entropy(z,labels)+F.cross_entropy(z.T,labels))/2;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%96==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  save_file(m.state_dict(),str(out/(arm+'.safetensors')));r=evaluator.evaluate(m,memory,roster,32);result=dict(arm=arm,sample_sha256=sha.hexdigest(),paired_validation=paired(m,pools['validation']),**r);results.append(result);print(json.dumps({k:v for k,v in result.items() if k!='cases'}),flush=True)
 assert results[0]['sample_sha256']==results[1]['sample_sha256'];report=dict(updates=768,source_only=True,warm_sha256=hashlib.sha256(warm.read_bytes()).hexdigest(),memory_unchanged=True,results=results,installed=False,music_quality_verified=False,scope='Beginning/end candidate encoder ablation with identical source cuts and loss. Source candidate retrieval remains explicit. Three user-rated prompts not used as training examples/preferences. Mechanical is a listener description; no invented pitch/rhythm diagnosis. Reused49contexts and held-out source-pair diagnostics, not final independent musicality test.');(ROOT/'training/reports/boundary-path-v65-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
