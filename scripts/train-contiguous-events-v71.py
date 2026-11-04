#!/usr/bin/env python3
"""Two complete unique-edge corpus passes; final weights only, no audition on failure."""
import sys,json,hashlib,random,time,importlib.util,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from training.causal_event_model import CausalEventModel,event_batch
from training.indexed_note_data import IndexedNotes,STYLES
from training.path_cycle_audit import block_cycle_summary
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/contiguous-events-v71';out.mkdir(exist_ok=False);folder=ROOT/'training/data/contiguous-melodies-v70';meta=json.loads((folder/'manifest.json').read_text());rows={}
 for split in ('train','validation'):
  p=folder/(split+'.jsonl');assert sha(p)==meta['splits'][split]['sha256'];rows[split]=[json.loads(line) for line in p.read_text().splitlines()]
 assert not {r['composition_id'] for r in rows['train']}&{r['composition_id'] for r in rows['validation']}
 # No contradictory same-meter phase edges are silently fed to the model.
 for split in rows:
  for r in rows[split]:
   for a,b,ta,tb in zip(r['note_context'],r['note_context'][1:],r['observed_timing'],r['observed_timing'][1:]):
    if ta[0]==tb[0]:
     bar=((ta[0]-1)//4+1)*96//(2,4,8,16)[(ta[0]-1)%4];assert (tb[1]-ta[1]-(b[0]-a[0]))%bar==0
 native=ROOT/'training/data/native-history-personal-v51';nm=json.loads((native/'manifest.json').read_text());val=IndexedNotes(native/'validation.jsonl',nm['splits']['validation']['sha256']);metric_rows=[]
 for style in STYLES:
  for work in sorted(val.pools[style]):
   ids=val.pools[style][work];metric_rows.append(val.row(ids[len(ids)//2]))
 helper=module('v69',ROOT/'scripts/train-causal-events-v69.py');audit=module('audit',ROOT/'scripts/audit-melodic-stagnation.py');roster=json.loads((ROOT/'training/runs/causal-events-v69/frozen-evaluation.json').read_text())['roster'];(out/'frozen-roster.json').write_text(json.dumps(roster,indent=2));warm=ROOT/'training/runs/causal-events-v69/all_transitions.safetensors';m=CausalEventModel(160);m.load_state_dict(load_file(str(warm)));initial=helper.source_metrics(m,metric_rows);opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.01);rng=random.Random(71042);logs=[];step=0;start=time.time();covered=[]
 for epoch in range(2):
  order=list(range(len(rows['train'])));rng.shuffle(order);seen=set();edges=0
  for at in range(0,len(order),24):
   ids=order[at:at+24];seen.update(ids);x,y,valid=event_batch([rows['train'][i] for i in ids]);m.train();z=m(x,True);loss=0.
   for j,v in enumerate(z):
    per=F.cross_entropy(v.transpose(1,2),y[:,:,j],reduction='none');loss=loss+(.25 if j==3 else 1)*((per*valid).sum(-1)/valid.sum(-1)).mean()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();step+=1;edges+=int(valid.sum())
   if step%200==0:print(json.dumps(dict(epoch=epoch+1,step=step,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  assert len(seen)==len(rows['train']);assert edges==meta['splits']['train']['counts']['unique_edges'];covered.append(dict(epoch=epoch+1,windows=len(seen),source_edges=edges));save_file(m.state_dict(),str(out/f'epoch{epoch+1}.safetensors'));print(json.dumps(dict(completed_epoch=epoch+1,step=step,**covered[-1])),flush=True)
 final=helper.source_metrics(m,metric_rows);cases=[]
 for r in roster:
  events=helper.generate(m,r);cases.append(dict(id=r['id'],cohort=r['cohort'],events=events,metrics=audit.metrics(events),cycles=block_cycle_summary(r['notes'][-1],events)))
 same24=sum(any(len({n[2] for n in c['events'][i:i+24]})==1 for i in range(73)) for c in cases);cycle3=sum(any(p['maximum_cycles']>=3 for p in c['cycles']) for c in cases);report=dict(warm_sha256=sha(warm),source_manifest_sha256=sha(folder/'manifest.json'),new_updates=step,source_corpus_passes=covered,source_works=meta['splits']['train']['works'],initial=initial,final=final,same24_or_longer=same24,cycle3=cycle3,summary=audit.aggregate([c['metrics'] for c in cases]),cases=cases,installed=False,music_quality_verified=False,decision='FAILED_LONG_LOOP_GATE_NO_AUDITION' if same24 or cycle3 else 'STRUCTURAL_GATE_ONLY_LISTENING_NOT_YET_APPROVED',scope='Full traversal of eligible uniquely validated source edges, not complete coverage of every raw score. Two final passes, no epoch/seed selection. Natural window/style distribution, different from balanced v69 sampling; cannot isolate deduplication alone. No retrieval, no generation-rule correction, no sealed test.');(ROOT/'training/reports/contiguous-events-v71-training.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2),flush=True)
if __name__=='__main__':main()
