#!/usr/bin/env python3
"""Matched main-note training vs auxiliary real future-pitch prediction; plain argmax evaluation."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.future_note_supervision import FutureNoteModel,future_labels
spec=importlib.util.spec_from_file_location('c',Path(__file__).with_name('continue-cross-style.py'));c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);h=c.helper


def train(seed):
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');data={s:dataset(r,64) for s,r in rows.items()};future,proof=future_labels(rows['train']);initial=Path(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt');state=torch.load(initial,weights_only=True)
 if state['data_hash']!=hash_ or state['seed']!=seed:raise ValueError('Wrong source checkpoint')
 out=Path(f'training/runs/future-note-task-personal-v26/seed-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);pools=h.style_pools(rows['train']);results=[]
 for arm,coefficient in (('main_only',0.),('future_task',.5)):
  torch.manual_seed(seed);model=FutureNoteModel(state['model']);anchor=h.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll'];reference=h.evaluate(model,data['test'],rows['test']);before_feedback=h.feedback(model,rows['test']);path=out/(arm+'.pt');rng=torch.Generator().manual_seed(seed+91000);opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01);logs=[]
  def save(p,epoch):torch.save(dict(model=model.state_dict(),seed=seed,epoch=epoch,data_hash=hash_,future_loss_coefficient=coefficient,use_scope='Personal noncommercial source research,not commercially cleared'),p)
  save(path,0)
  for epoch in range(8):
   model.train();x,y,*_=data['train']
   for _ in range(104):
    idx=h.style_batch(pools,32,rng);z,extra=model(x[idx],return_future=True);loss=F.cross_entropy(z[0],y[idx,0])+.25*sum(F.cross_entropy(a,y[idx,j]) for j,a in enumerate(z[1:],1))
    if coefficient:
     auxiliary=[F.cross_entropy(a,future[idx,j],ignore_index=-100) for j,a in enumerate(extra) if (future[idx,j]!=-100).any()]
     if auxiliary:loss+=coefficient*sum(auxiliary)/len(auxiliary)
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
   val=h.evaluate(model,data['validation'],rows['validation']);selected,failed=c.checkpoint_gate(val,anchor,best);entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],selected=selected,failed_retention_domains=failed);logs.append(entry)
   if selected:best=val['macro_style_pitch_nll'];save(path,epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(out/(arm+'-last.pt'),8);last=h.evaluate(model,data['test'],rows['test']);last_feedback=h.feedback(model,rows['test']);chosen=torch.load(path,weights_only=True);model.load_state_dict(chosen['model'])
  results.append(dict(seed=seed,arm=arm,selected_epoch=chosen['epoch'],test=h.evaluate(model,data['test'],rows['test']),feedback=h.feedback(model,rows['test']),unselected_last_test=last,unselected_last_feedback=last_feedback,reference=reference,reference_feedback=before_feedback,logs=logs))
 report=dict(seed=seed,data_hash=hash_,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),future_label_proof=proof,protocol='8epochs104updates,main96style-balanced,lr1e-4AdamW,clip1,pitchCE+0.25otherheads; matched future-head forwards both arms; auxiliary true next2/3/4absolute pitch CE0vs0.5; no teacher/repeat penalties/output repair; strict old validation retention+epoch0',experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
