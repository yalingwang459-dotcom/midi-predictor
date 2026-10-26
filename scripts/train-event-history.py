#!/usr/bin/env python3
"""Matched teacher-forced versus complete self-fed event continuation training."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.event_history_training import continuation_loss
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec2=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(audit)


def train(seed,horizon=4):
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/source-integrity-personal-v29');source=Path(f'training/runs/source-repair-personal-v30/seed-{seed}/repaired.pt');state=torch.load(source,weights_only=True)
 if state['data_hash']!=hash_ or state['seed']!=seed:raise ValueError('Wrong warm start')
 family='event-history-personal-v31' if horizon==4 else 'event-history-long-personal-v31'
 out=Path(f'training/runs/{family}/seed-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);results=[]
 for arm,self_fed in (('teacher_forced',False),('self_fed',True)):
  arm_hash=hash_
  data={s:dataset(r,64) for s,r in rows.items()};pools=h.style_pools(rows['train']);eligible=[r for r in rows['train'] if r['context_notes']>horizon];aux_data=dataset(eligible,64);aux_pools=h.style_pools(eligible)
  torch.manual_seed(seed);m=FreshNoteModel('attention');m.load_state_dict(state['model']);anchor=h.evaluate(m,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll'];before=h.evaluate(m,data['test'],rows['test']);opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01);rng=torch.Generator().manual_seed(seed+111000);aux_rng=torch.Generator().manual_seed(seed+112000);logs=[];counts={};path=out/(arm+'.pt')
  def save(path,epoch):torch.save(dict(model=m.state_dict(),architecture='attention',seed=seed,epoch=epoch,data_hash=arm_hash,self_fed=self_fed,auxiliary_weight=.5,continuation_steps=horizon,use_scope='Personal noncommercial source research,not commercially cleared'),path)
  save(path,0)
  for epoch in range(4):
   lr=.0001*(1-.8*epoch/3)
   for group in opt.param_groups:group['lr']=lr
   m.train();x,y,*_=data['train']
   for _ in range(104):
    ix=h.style_batch(pools,32,rng)
    xx=x[ix]
    z=m(xx);loss=F.cross_entropy(z[0],y[ix,0])+.25*sum(F.cross_entropy(a,y[ix,j]) for j,a in enumerate(z[1:],1));ai=h.style_batch(aux_pools,4 if horizon==4 else 1,aux_rng);aux_loss,stats=continuation_loss(m,aux_data[0][ai],aux_data[1][ai],steps=horizon,self_fed=self_fed);loss=loss+.5*aux_loss
    for key,value in stats.items():counts[key]=counts.get(key,0)+value
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   val=h.evaluate(m,data['validation'],rows['validation']);selected=val['macro_style_pitch_nll']<best;entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],validation_accuracy=val['macro_style_pitch_accuracy'],selected=selected);logs.append(entry)
   if selected:best=val['macro_style_pitch_nll'];save(path,epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(out/(arm+'-last.pt'),4);last=h.evaluate(m,data['test'],rows['test']);last_feedback=h.feedback(m,rows['test']);chosen=torch.load(path,weights_only=True);m.load_state_dict(chosen['model']);f5=next(r for r in rows['test'] if r['song_id']=='pop:428' and r['context_notes']>=20)
  results.append(dict(seed=seed,arm=arm,selected_epoch=chosen['epoch'],data_hash=arm_hash,counts=counts,before=before,test=h.evaluate(m,data['test'],rows['test']),feedback=h.feedback(m,rows['test']),f5_timed=audit.raw_rollout(m,f5),unselected_last_test=last,unselected_last_feedback=last_feedback,logs=logs))
 report=dict(seed=seed,horizon=horizon,auxiliary_batch=12 if horizon==4 else 3,data_hash=hash_,initial_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),protocol=f'4epochs104updates,main96balanced+aux{12 if horizon==4 else 3}balanced,AdamW1e-4->2e-5,clip1; same selected v30 repaired checkpoint,all parameters trainable; main pitchCE+.25other heads; .5 auxiliary mean{horizon+1}next-event CEs,{horizon}appended events teacher-forced vs raw self-fed pitch/gap/duration/velocity/phase; same extra inference passes in both arms, matched dropout/sampling; v29 TRAIN, original holdouts; select validation macro pitchNLL incl epoch0; raw argmax,no output rules',experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--horizon',type=int,choices=(4,24),default=4);p.add_argument('--seed',type=int,choices=(42,43,44),required=True);a=p.parse_args();train(a.seed,a.horizon)
