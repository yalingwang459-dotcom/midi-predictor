#!/usr/bin/env python3
"""Frozen compact model, learned repeat/change calibration with vs without explicit observed state."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset,TemporalNoteModel
from training.repeat_decision_model import RepeatDecisionModel,repeat_state_features
from training.repeat_unlikelihood import repeat_diagnostics
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'));c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);h=c.helper


def encode(model,data):
 x,y,*_=data;hidden=[];odds=[]
 with torch.inference_mode():
  for i in range(0,len(x),256):
   z,a=TemporalNoteModel.forward(model.base,x[i:i+256],return_hidden=True);hidden.append(a.clone());odds.append((z[0][:,127]-torch.logsumexp(torch.cat((z[0][:,:127],z[0][:,128:]),-1),-1)).clone())
 return torch.cat(hidden),repeat_state_features(x),torch.cat(odds),(y[:,0]==127).float()


def train(seed):
 torch.set_num_threads(1);folder=Path('training/data/expanded-repertoire-personal-v16');manifest,rows,hash_=load_data(folder);mine=Path('training/data/repeat-decision-personal-v22');proof=json.loads((mine/'manifest.json').read_text())
 if proof['parent_data_hash']!=hash_ or hashlib.sha256((mine/'repeat.jsonl').read_bytes()).hexdigest()!=proof['files']['repeat.jsonl']:raise ValueError('Repeat pool changed')
 rr=[json.loads(s) for s in (mine/'repeat.jsonl').read_text().splitlines()];train_groups={r['composition_id'] for r in rows['train']}
 if any(r['composition_id'] not in train_groups for r in rr):raise ValueError('Nontraining repeat work')
 data={s:dataset(r,64) for s,r in rows.items()};rd=dataset(rr,64);initial=Path(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt');state=torch.load(initial,weights_only=True)
 if state['seed']!=seed or state['data_hash']!=hash_:raise ValueError('Wrong parent')
 out=Path(f'training/runs/repeat-decision-personal-v22/seed-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);probe=RepeatDecisionModel(state['model']);main=encode(probe,data['train']);aux=encode(probe,rd);pools=h.style_pools(rows['train']);rp=h.style_pools(rr);results=[]
 for arm,features in (('hidden_only',False),('explicit_state',True)):
  torch.manual_seed(seed);model=RepeatDecisionModel(state['model'],features);anchor=h.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll'];before=h.evaluate(model,data['test'],rows['test']);before_feedback=h.feedback(model,rows['test'])
  path=out/(arm+'.pt')
  def save(p,epoch):torch.save(dict(model=model.state_dict(),seed=seed,epoch=epoch,data_hash=hash_,use_features=features,use_scope='Personal noncommercial source research,not commercially cleared'),p)
  save(path,0);rng=torch.Generator().manual_seed(seed+71000);arng=torch.Generator().manual_seed(seed+72000);opt=torch.optim.AdamW(model.decision.parameters(),lr=.001,weight_decay=.01);logs=[]
  def logits(encoded,idx):
   hidden,explicit,base,target=encoded;f=explicit[idx] if features else torch.zeros_like(explicit[idx]);return base[idx]+model.decision(torch.cat((hidden[idx],f),-1)).squeeze(-1),target[idx]
  for epoch in range(8):
   model.train()
   for _ in range(104):
    idx=h.style_batch(pools,32,rng);j=h.style_batch(rp,16,arng);a,t=logits(main,idx);b,u=logits(aux,j);loss=F.binary_cross_entropy_with_logits(a,t)+.5*F.binary_cross_entropy_with_logits(b,u)
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.decision.parameters(),1);opt.step()
   val=h.evaluate(model,data['validation'],rows['validation']);eligible,failed=c.checkpoint_gate(val,anchor,best);entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],selected=eligible,failed_retention_domains=failed);logs.append(entry)
   if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(out/(arm+'-last.pt'),8);last=h.evaluate(model,data['test'],rows['test']);last_feedback=h.feedback(model,rows['test']);selected=torch.load(path,weights_only=True);model.load_state_dict(selected['model'])
  results.append(dict(seed=seed,arm=arm,selected_epoch=selected['epoch'],parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),before=before,before_feedback=before_feedback,after=h.evaluate(model,data['test'],rows['test']),after_feedback=h.feedback(model,rows['test']),after_repeat=repeat_diagnostics(model,data['test']),unselected_last=last,unselected_last_feedback=last_feedback,logs=logs,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 report=dict(seed=seed,data_hash=hash_,repeat_pool_proof=proof,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),protocol='8epochs104steps,head-onlyAdamW0.001,main96balanced+0.5repeat48balanced BCE; frozen v20base; hidden_only vs explicit8features; same seeds/data; unchanged validationNLLretention and epoch0; no hard guard',experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
