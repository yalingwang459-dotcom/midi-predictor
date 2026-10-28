#!/usr/bin/env python3
"""Matched suffix augmentation doses with full-history rehearsal."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.trajectory_diagnostics import repetition_runs
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def short_metrics(m,rows):
 x,y,*_=dataset(rows,64);m.eval();pred=[];loss=[]
 with torch.inference_mode():
  for i in range(0,len(x),128):
   z=m(x[i:i+128])[0];pred.extend(z.argmax(-1).tolist());loss.extend(F.cross_entropy(z,y[i:i+128,0],reduction='none').tolist())
 result={}
 for name,ids in [('native_context1',[i for i,r in enumerate(rows) if r['context_notes']==1]),('native_context2to4',[i for i,r in enumerate(rows) if 2<=r['context_notes']<=4])]:
  result[name]=dict(count=len(ids),source_match=sum(pred[i]==int(y[i,0]) for i in ids)/len(ids),repeat_prediction=sum(pred[i]==127 for i in ids)/len(ids),source_repeat=sum(int(y[i,0])==127 for i in ids)/len(ids),pitch_nll=sum(loss[i] for i in ids)/len(ids))
 return result

def train(seed):
 torch.set_num_threads(1);_,rows,dh=load_data('training/data/source-integrity-personal-v29');initial=Path(f'training/runs/trajectory-margin-personal-v35/seed-{seed}/absolute-last.pt');state=torch.load(initial,weights_only=True)
 if state['data_hash']!=dh:raise ValueError('Wrong warm start')
 root=Path(f'training/runs/suffix-dose-personal-v38/seed-{seed}')
 if root.exists():raise ValueError('Refuse to overwrite run')
 root.mkdir(parents=True);data={split:dataset(rr,64) for split,rr in rows.items()};variants={k:dataset(rows['train'],k) for k in (1,4,16,64)}
 for v in variants.values():
  assert torch.equal(v[1],data['train'][1]) and torch.equal(v[2],data['train'][2])
 pools=h.style_pools(rows['train']);chosen=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  ids=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda w:hashlib.sha256(w.encode()).hexdigest())[:2]
  for ident in ids:
   rr=[r for r in rows['test'] if r['song_id']==ident];chosen.append(next((r for r in rr if r['context_notes']>=20),max(rr,key=lambda r:r['context_notes'])))
 results=[]
 for arm,dose in (('full',0),('short25',3),('short50',6),('short75',9)):
  torch.manual_seed(seed);m=FreshNoteModel();m.load_state_dict(state['model'],strict=True);val=h.evaluate(m,data['validation'],rows['validation']);best=val['macro_style_pitch_nll'];opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01);rng=torch.Generator().manual_seed(seed+137000);context_rng=torch.Generator().manual_seed(seed+138000);logs=[];counts={k:0 for k in (1,4,16,64)}
  def save(path,epoch):torch.save(dict(model=m.state_dict(),seed=seed,epoch=epoch,data_hash=dh,arm=arm,short_context_dose=dose/12,use_scope='Personal research only,not commercially cleared'),path)
  save(root/(arm+'.pt'),0)
  for epoch in range(4):
   for group in opt.param_groups:group['lr']=.0001*(1-.8*epoch/3)
   m.train()
   for step in range(104):
    ids=h.style_batch(pools,32,rng);choices=torch.randint(12,(len(ids),),generator=context_rng);x=data['train'][0][ids].clone();y=data['train'][1][ids]
    for j,k in enumerate((1,4,16)):
     mask=(choices<dose)&(choices%3==j);x[mask]=variants[k][0][ids[mask]];counts[k]+=int(mask.sum())
    counts[64]+=int((choices>=dose).sum())
    z=m(x);loss=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   val=h.evaluate(m,data['validation'],rows['validation']);entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],validation_accuracy=val['macro_style_pitch_accuracy']);logs.append(entry)
   if val['macro_style_pitch_nll']<best:best=val['macro_style_pitch_nll'];save(root/(arm+'.pt'),epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(root/(arm+'-last.pt'),4)
  last=dict(test=h.evaluate(m,data['test'],rows['test']),validation_short=short_metrics(m,rows['validation']),raw=[dict(work=r['song_id'],result=audit.raw_rollout(m,r)) for r in chosen])
  selected=torch.load(root/(arm+'.pt'),weights_only=True);m.load_state_dict(selected['model'],strict=True)
  result=dict(seed=seed,arm=arm,selected_epoch=selected['epoch'],selected=dict(test=h.evaluate(m,data['test'],rows['test']),validation_short=short_metrics(m,rows['validation']),raw=[dict(work=r['song_id'],result=audit.raw_rollout(m,r)) for r in chosen]),last=last,logs=logs,requested_context_counts=counts,short_context_dose=dose/12)
  results.append(result)
 report=dict(seed=seed,data_hash=dh,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),protocol='4epochs104updates,main96balanced,sourceCEpitch+.25otherheads,AdamW1e-4->2e-5,clip1; requested short-context dose0/25/50/75percent; short requests1/4/16uniform,remaining full64; real source next target preserved; same sample and dropout streams,all arms draw identical randint12 context choices; no trajectory preference or repeat loss. Full original validation macro pitchNLL selection including epoch0. No test-based adjustments.',experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (root/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
