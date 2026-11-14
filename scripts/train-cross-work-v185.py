#!/usr/bin/env python3
"""Matched warm continuation with whole-work TRAIN source expansion, no repairs."""
import copy,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.attack_candidate_batch import candidate_batch
from training.attack_onset_delta import add_onset_labels,onset_attack_loss

def load_helper():
 s=importlib.util.spec_from_file_location('parent183',ROOT/'scripts/train-visible-current-v183.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def data():
 h=load_helper();_,_,rows,vocab,deltas,events,trace,_,_,_,_=h.data()
 vocab=copy.deepcopy(vocab);vocab['durations'].append('3');deltas=list(deltas)+['3']
 bach=json.loads(gzip.decompress((ROOT/'training/research-archives/cross-work-v184/candidates.json.gz').read_bytes()))
 lines=[dict(line='op50',rows=rows,raw_events=events)]+bach
 for line in lines:
  history=visible_history(line['raw_events']);n=len(line['rows']);assert len(history)==n+1
  line['seq']=completed_features(history[:n]);line['metadata']=torch.tensor([visible_vector(e) for e in history[:n]])
  line['batch']=add_onset_labels(candidate_batch(line['rows'],vocab['durations'],vocab['waits']),line['rows'],deltas)
 return h,lines,vocab,deltas,events,trace

def expanded(saved,model):
 out=copy.deepcopy(saved);state=model.state_dict()
 for key,old in saved['model'].items():
  if old.shape==state[key].shape:state[key]=old.clone()
  else:
   assert key in ('heads.2.weight','heads.2.bias','heads.4.weight','heads.4.bias')
   assert state[key].shape[0]==old.shape[0]+1 and state[key].shape[1:]==old.shape[1:]
   state[key][:len(old)]=old
 out['model']=state
 for index,(name,param) in enumerate(model.named_parameters()):
  moments=out['optimizer']['state'].get(index,{})
  for key in ('exp_avg','exp_avg_sq'):
   if key in moments and moments[key].shape!=param.shape:
    value=torch.zeros_like(param);value[:len(moments[key])]=moments[key];moments[key]=value
 return out

def query(model,line,ids):return model.queries(line['seq'],ids,line['metadata'])
def labels(line,ids):return {k:v[ids] for k,v in line['batch'].items() if k in ('labels','label_mask','onset_labels','onset_mask')}
def metrics(model,lines):
 out=[];model.eval()
 with torch.no_grad():
  for line in lines:
   ids=list(range(len(line['rows'])));z=query(model,line,ids);b=labels(line,ids)
   out.append(dict(line=line['line'],rows=len(ids),loss=float(onset_attack_loss(z,b)),pitch_accuracy=float((z[0].argmax(-1)==b['labels'][:,0]).float().mean())))
 return out

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/cross-work-v185';folder.mkdir(exist_ok=True)
 report=ROOT/'training/reports/cross-work-v185.json'
 if report.exists() and json.loads(report.read_text())['complete']:print('Already complete;0new updates');return
 h,lines,vocab,deltas,events,trace=data()
 protocol=dict(seeds=[17,29],arms=['op50_only','two_works'],from_step=1536,to_step=1792,updates_per_run=256,batch_size=64,
  durations=vocab['durations'],waits=vocab['waits'],deltas=deltas,
  source_sha256=sha(ROOT/'training/research-archives/cross-work-v184/candidates.json.gz'),
  parents={str(s):sha(ROOT/f'training/research-archives/visible-current-v183/visible_current-{s}-1536.pt') for s in (17,29)},
  split='Op50 and BWV1013 complete work groups TRAIN-only sandbox; Bach historical TRAIN reuse, not untouched evaluation. All reserved sets unchanged.',
  comparison='Same expanded initial tensors/AdamW/RNG/loss/clip,256updates each. Control64Op50 queries; treatment32Op50+32Bach, one uniformly sampled whole movement per step. Equal update/query budget, not equal tokens/FLOPs or Op50 exposure. Added duration3/onset3 derived only from designated TRAIN sources; no generated-history source labels, output repair or promotion.',installed=False)
 pp=ROOT/'training/reports/cross-work-v185-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[]
 for seed in (17,29):
  torch.manual_seed(seed);template=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True)
  parent=torch.load(ROOT/f'training/research-archives/visible-current-v183/visible_current-{seed}-1536.pt',weights_only=False)
  initial=expanded(parent,template);gen=torch.Generator().manual_seed(seed+185000)
  schedule=[]
  for _ in range(256):
   op=torch.randint(len(lines[0]['rows']),(64,),generator=gen).tolist();line=int(torch.randint(1,5,(1,),generator=gen));bach=torch.randint(len(lines[line]['rows']),(32,),generator=gen).tolist();schedule.append((op,line,bach))
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';rp=folder/(name+'.json')
   if rp.exists():results.append(json.loads(rp.read_text()));continue
   model=copy.deepcopy(template);model.load_state_dict(initial['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(copy.deepcopy(initial['optimizer']));torch.set_rng_state(initial['rng'])
   curve=[dict(step=1536,metrics=metrics(model,lines))]
   resume=folder/(name+'-1664.pt');start=0
   if resume.exists():
    saved=torch.load(resume,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'];start=128
   for step,(op,line,bach) in enumerate(schedule[start:],start):
    model.train();opt.zero_grad()
    if arm=='op50_only':loss=onset_attack_loss(query(model,lines[0],op),labels(lines[0],op))
    else:loss=.5*(onset_attack_loss(query(model,lines[0],op[:32]),labels(lines[0],op[:32]))+onset_attack_loss(query(model,lines[line],bach),labels(lines[line],bach)))
    assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (128,256):
     at=1536+step+1;curve.append(dict(step=at,metrics=metrics(model,lines)));dest=folder/(name+f'-{at}.pt');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=at),dest);print(name,at,curve[-1],flush=True)
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace)
   blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob)
   result=dict(seed=seed,arm=arm,curve=curve,op50_reused_feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),checkpoint_sha256=sha(folder/(name+'-1792.pt')));write(rp,result);results.append(result)
 write(report,dict(complete=True,new_optimizer_updates=1024,protocol_sha256=sha(pp),results=results,promoted=False,installed=False))
 print('Complete;1024newupdates;no promotion',flush=True)
if __name__=='__main__':main()
