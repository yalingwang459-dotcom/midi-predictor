#!/usr/bin/env python3
"""Learn source prefix/path compatibility; evaluate source-backed one-note plans."""
import sys,json,random,hashlib,time,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from training.source_path_model import SourcePathModel,encode_events,realize_path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit_module():
 s=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-melodic-stagnation.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.manual_seed(61042);out=ROOT/'training/runs/source-path-v61';out.mkdir(exist_ok=False);folder=ROOT/'training/data/native-history-personal-v51';meta=json.loads((folder/'manifest.json').read_text());pools={};groups={};counts={}
 for split in ('train','validation'):
  p=folder/(split+'.jsonl');assert sha(p)==meta['splits'][split]['sha256'];pool={};ids=set()
  with p.open() as f:
   for line in f:
    r=json.loads(line);ns=r['note_context']+[r['note_target']]
    if len(ns)<16:continue
    assert all(b[0]>=a[0]+a[3] for a,b in zip(ns,ns[1:]))
    pool.setdefault(r['style'],{}).setdefault(r['composition_id'],[]).append(r);ids.add(r['composition_id'])
  pools[split]=pool;groups[split]=ids;counts[split]=dict(works=len(ids),rows=sum(len(v) for g in pool.values() for v in g.values()))
 assert not groups['train']&groups['validation'];rng=random.Random(61042);memory=[]
 # Two deterministic hash-selected examples per training work, no output filtering.
 for style,g in sorted(pools['train'].items()):
  for work,rows in sorted(g.items()):
   for r in sorted(rows,key=lambda r:hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest())[:2]:
    ns=r['note_context']+[r['note_target']];memory.append(dict(work=work,style=style,context=ns[:-8],future=ns[-8:]))
 old_roster=json.loads((ROOT/'training/runs/joint-event-v59/frozen-roster.json').read_text());used={r['id'] for r in old_roster};fresh=[]
 for style,g in sorted(pools['validation'].items()):
  for work in sorted(set(g)-used)[:6]:
   r=g[work][0];fresh.append(dict(id=work,notes=r['note_context'][:16]))
 roster=[dict(id=r['id'],notes=r['notes']) for r in old_roster]+fresh
 (out/'frozen-inputs.json').write_text(json.dumps(dict(memory=memory,roster=roster,data=counts),indent=2));model=SourcePathModel();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01);digest=hashlib.sha256();start=time.time()
 for step in range(384):
  cs=[];fs=[]
  for style,g in sorted(pools['train'].items()):
   for work in rng.sample(sorted(g),16):
    r=rng.choice(g[work]);ns=r['note_context']+[r['note_target']];cut=rng.randint(8,len(ns)-8);context=ns[max(0,cut-rng.choice((1,3,8,16,32))):cut];future=ns[cut:cut+8];digest.update(json.dumps([work,cut,ns]).encode());cs.append(encode_events(context,context[-1][2]));fs.append(encode_events(future,context[-1][2],context[-1]))
  model.train();c=model.embed(cs,'context');f=model.embed(fs,'future');scores=c@f.T/.1;labels=torch.arange(len(cs));loss=(F.cross_entropy(scores,labels)+F.cross_entropy(scores.T,labels))/2;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  if (step+1)%96==0:print(json.dumps(dict(step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
 torch.save(dict(model=model.state_dict(),updates=384),out/'model.pt');model.eval();audit=audit_module();results=[]
 with torch.inference_mode():
  db=torch.cat([model.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)])
  for arm in ('learned_context','shuffled_context'):
   cases=[]
   for index,r in enumerate(roster):
    notes=[tuple(n) for n in r['notes']];events=[];selected=[];queue=[]
    for step in range(24):
     if not queue:
      query=notes[-32:] if arm=='learned_context' else [tuple(n) for n in roster[(index+1)%len(roster)]['notes']][-32:];q=model.embed([encode_events(query,query[-1][2])],'context');scores=(q@db.T)[0];order=torch.argsort(scores,descending=True)
      for k in order.tolist():
       item=memory[k];path=realize_path(notes,item['context'],item['future'])
       if path is not None:queue=path;selected.append(dict(memory_index=k,work=item['work'],similarity=float(scores[k])));break
      if not queue:raise ValueError('No valid transposable source path')
     n=tuple(queue.pop(0));assert n[0]>=notes[-1][0]+notes[-1][3];notes.append(n);events.append(n)
    cases.append(dict(id=r['id'],events=events,paths=selected,metrics=audit.metrics(events)))
   results.append(dict(arm=arm,summary=audit.aggregate([c['metrics'] for c in cases]),same24=sum(len({n[2] for n in c['events']})==1 for c in cases),cases=cases))
 report=dict(data=counts,split_disjoint=True,optimizer_updates=384,memory_size=len(memory),memory_training_only=True,training_sample_sha256=digest.hexdigest(),checkpoint_sha256=sha(out/'model.pt'),results=results,fresh_validation_works=len(fresh),roster_size=len(roster),music_quality_verified=False,installed=False,scope='Learned contrastive retrieval of complete source futures. One uniform source-path transposition preserves intervals/rhythm; source notes are reused, not unrestricted novel composition. Eight-event plan advanced only on acceptance; research rollout assumes every suggestion accepted. Shuffled-context ablation tests conditioning; metrics alone do not verify musical matching. Personal research rights only.')
 (ROOT/'training/reports/source-path-v61-pilot.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([dict(arm=r['arm'],same24=r['same24'],summary=r['summary']) for r in results],indent=2),flush=True)
if __name__=='__main__':main()
