#!/usr/bin/env python3
"""Source-contiguous future-event auxiliary training, no generation patches."""
import sys,json,random,hashlib,importlib.util,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from training.capacity_note_model import CapacityNoteModel
from training.phrase_future_model import PhraseFutureModel
from training.temporal_note_model import features
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/phrase-future-v60';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';manifest=json.loads((folder/'manifest.json').read_text());pools={};ids={};counts={}
 # Only already validated contiguous native histories. Never join separate rows.
 for split in ('train','validation'):
  path=folder/(split+'.jsonl');assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['splits'][split]['sha256'];groups={};n=0
  with path.open() as f:
   for line in f:
    r=json.loads(line);ns=r['note_context']+[r['note_target']]
    assert all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:]))
    if len(ns)<16:continue
    groups.setdefault(r['style'],{}).setdefault(r['composition_id'],[]).append(r);n+=1
  pools[split]=groups;ids[split]={k for v in groups.values() for k in v};counts[split]=dict(rows=n,works=len(ids[split]),styles={s:len(g) for s,g in groups.items()})
 assert not ids['train']&ids['validation'];(out/'data-audit.json').write_text(json.dumps(counts,indent=2))
 roster=json.loads((ROOT/'training/runs/joint-event-v59/frozen-roster.json').read_text());(out/'frozen-roster.json').write_text(json.dumps(roster,indent=2));warm=ROOT/'training/runs/expanded-repertoire-v46/42-expanded.pt';state=torch.load(warm,weights_only=True)['model'];helper=module('v59',ROOT/'scripts/train-joint-event-v59.py');audit=module('audit',ROOT/'scripts/audit-melodic-stagnation.py');results=[]
 for arm in ('next_only','future8'):
  torch.manual_seed(60042);m=PhraseFutureModel();m.load_state_dict(state,strict=False);opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.01);rng=random.Random(60042);digest=hashlib.sha256();start=time.time()
  for step in range(256):
   xs=[];ys=[]
   for style,groups in sorted(pools['train'].items()):
    for _ in range(16):
     work=rng.choice(sorted(groups));r=rng.choice(groups[work]);ns=r['note_context']+[r['note_target']];cut=rng.randint(8,len(ns)-8);context=ns[:cut];future=ns[cut:cut+8];timing=r['observed_timing'][:cut];digest.update(json.dumps([work,ns,cut]).encode());xs.append(features(context,timing,64));ys.append([[n[2]-context[-1][2]+127,n[0]-ns[cut+j-1][0]-ns[cut+j-1][3],n[3],min(15,n[4]//8)] for j,n in enumerate(future)])
   x=torch.tensor(xs);y=torch.tensor(ys);m.train();z=m(x,True);horizons=1 if arm=='next_only' else 8;loss=sum(F.cross_entropy(z[j][:,:horizons].reshape(-1,z[j].shape[-1]),y[:,:horizons,j].reshape(-1))*(.25 if j==3 else 1) for j in range(4));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%64==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  torch.save(dict(model=m.state_dict(),arm=arm,steps=256),out/(arm+'.pt'));m.eval();cases=[dict(id=r['id'],events=(events:=helper.generate(m,r['notes'],r['timing'])),metrics=audit.metrics(events)) for r in roster];results.append(dict(arm=arm,sample_sha256=digest.hexdigest(),summary=audit.aggregate([c['metrics'] for c in cases]),cases=cases))
 assert results[0]['sample_sha256']==results[1]['sample_sha256'];report=dict(data_audit=counts,split_disjoint=True,source_contiguous=True,optimizer_updates=512,results=results,installed=False,music_quality_verified=False,scope='Exploratory auxiliary future8 supervision. External generation returns only first-head note; no planned phrase exposed, no repeat cap, no pitch reweighting. Validation roster reused from rejected v59, not independent confirmation.');(ROOT/'training/reports/phrase-future-v60-pilot.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([dict(arm=r['arm'],summary=r['summary']) for r in results],indent=2))
if __name__=='__main__':main()
