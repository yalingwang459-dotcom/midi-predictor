#!/usr/bin/env python3
"""Matched source-only pilot; no generated pseudo-labels or inference penalties."""
import sys,json,random,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from training.capacity_note_model import CapacityNoteModel
from training.joint_event_model import JointEventModel
from training.native_note_records import batch
from training.indexed_note_data import IndexedNotes,STYLES
from training.temporal_note_model import features
import importlib.util
ROOT=Path(__file__).resolve().parents[1]
def load_audit():
 s=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-melodic-stagnation.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@torch.inference_mode()
def generate(m,notes,timing):
 from training.motif_plan import next_phase
 notes=list(notes);timing=list(timing);events=[]
 for _ in range(24):
  z=m(torch.tensor([features(notes,timing,64)]));p=notes[-1][2]+int(z[0].argmax())-127;g=int(z[1][0,:49].argmax());d=int(z[2][0,1:97].argmax())+1;v=min(127,int(z[3].argmax())*8+4);n=(notes[-1][0]+notes[-1][3]+g,0,p,d,v);timing.append(next_phase(notes[-1],timing[-1],g));notes.append(n);events.append(n)
 return events

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/joint-event-v59';out.mkdir(exist_ok=False)
 folder=ROOT/'training/data/native-history-personal-v51';meta=json.loads((folder/'manifest.json').read_text());train=IndexedNotes(folder/'train.jsonl',meta['splits']['train']['sha256']);val=IndexedNotes(folder/'validation.jsonl',meta['splits']['validation']['sha256']);roster=[];counts={s:0 for s in STYLES};seen=set()
 for i in range(len(val)):
  r=val.row(i)
  if len(r['note_context'])>=8 and r['composition_id'] not in seen and counts[r['style']]<6:
   seen.add(r['composition_id']);counts[r['style']]+=1;roster.append(dict(id=r['composition_id'],notes=r['note_context'],timing=r['observed_timing']))
 for p in range(48,85,3):roster.append(dict(id=f'cold:{p}',notes=[[0,0,p,24,80]],timing=[[14,0]]))
 (out/'frozen-roster.json').write_text(json.dumps(roster,indent=2));warm=ROOT/'training/runs/expanded-repertoire-v46/42-expanded.pt';state=torch.load(warm,weights_only=True)['model'];audit=load_audit();results=[]
 for arm in ('independent','joint'):
  torch.manual_seed(59042);m=CapacityNoteModel(160) if arm=='independent' else JointEventModel();missing=m.load_state_dict(state,strict=arm=='independent');opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.01);rng=random.Random(59042);digest=hashlib.sha256();start=time.time()
  for step in range(256):
   ids=sum([train.sample(s,16,rng) for s in STYLES],[]);digest.update(json.dumps(ids).encode());x,y=batch([train.row(i) for i in ids]);m.train();z=m(x,y) if arm=='joint' else m(x)
   # Equal pitch/gap/duration importance in both arms; isolate conditional structure.
   loss=sum(F.cross_entropy(z[j],y[:,j]) for j in range(3))+.25*F.cross_entropy(z[3],y[:,3]);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%64==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss.detach()),seconds=time.time()-start)),flush=True)
  torch.save(dict(model=m.state_dict(),updates=256,arm=arm),out/(arm+'.pt'));m.eval();cases=[dict(id=r['id'],events=(events:=generate(m,r['notes'],r['timing'])),metrics=audit.metrics(events)) for r in roster];results.append(dict(arm=arm,sample_sha256=digest.hexdigest(),summary=audit.aggregate([c['metrics'] for c in cases]),cases=cases))
 assert results[0]['sample_sha256']==results[1]['sample_sha256']
 report=dict(optimizer_updates=512,source_only=True,matched_sampling=True,roster_compositions=counts,cold_starts=13,results=results,installed=False,music_quality_verified=False,scope='Exploratory validation pilot, not independent test or approved model. No inference repeat limits or pitch reweighting.');(ROOT/'training/reports/joint-event-v59-pilot.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([dict(arm=r['arm'],summary=r['summary']) for r in results],indent=2),flush=True)
if __name__=='__main__':main()
