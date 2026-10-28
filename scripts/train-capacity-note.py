#!/usr/bin/env python3
"""Matched80vs160width pilot; shared input embeddings, fresh full encoders/heads."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.capacity_note_model import CapacityNoteModel
from training.fresh_note_model import FreshNoteModel
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
spec=importlib.util.spec_from_file_location('short',Path(__file__).with_name('train-suffix-context.py'));short=importlib.util.module_from_spec(spec);spec.loader.exec_module(short)

@torch.inference_mode()
def benchmark(m,x):
 m.eval();one=x[:1]
 for _ in range(10):m(one)
 elapsed=[]
 for _ in range(100):
  start=time.perf_counter();m(one);elapsed.append(1000*(time.perf_counter()-start))
 elapsed.sort()
 return dict(measured='CPU single-thread forward only, prebuilt64-note tensor; excludes feature construction,API,UI,audio; not Mac certification',samples=len(elapsed),median_ms=elapsed[len(elapsed)//2],p95_ms=elapsed[math.ceil(.95*len(elapsed))-1])

def train(seed):
 torch.set_num_threads(1);_,rows,dh=load_data('training/data/source-integrity-personal-v29');initial=Path(f'training/runs/trajectory-margin-personal-v35/seed-{seed}/absolute-last.pt');state=torch.load(initial,weights_only=True)
 if state['data_hash']!=dh or state['seed']!=seed:raise ValueError('Wrong input embedding source')
 root=Path(f'training/runs/capacity-note-personal-v39/seed-{seed}')
 if root.exists():raise ValueError('Refuse to overwrite experiment')
 root.mkdir(parents=True);data={split:dataset(rr,64) for split,rr in rows.items()};pools=h.style_pools(rows['train']);prompts=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  works=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda w:hashlib.sha256(w.encode()).hexdigest())[:2]
  for work in works:
   rr=[r for r in rows['test'] if r['song_id']==work];prompts.append(next((r for r in rr if r['context_notes']>=20),max(rr,key=lambda r:r['context_notes'])))
 parent=FreshNoteModel();parent.load_state_dict(state['model'],strict=True);parent.eval();reference=dict(validation=h.evaluate(parent,data['validation'],rows['validation']),test=h.evaluate(parent,data['test'],rows['test']),validation_short=short.short_metrics(parent,rows['validation']),raw=[dict(work=r['song_id'],result=audit.raw_rollout(parent,r)) for r in prompts]);results=[]
 for width in (80,160):
  torch.manual_seed(seed);m=CapacityNoteModel(width,state['model']);parameters=sum(p.numel() for p in m.parameters());opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01);rng=torch.Generator().manual_seed(seed+139000);logs=[];best=h.evaluate(m,data['validation'],rows['validation'])['macro_style_pitch_nll'];counts={s:0 for s in h.STYLES};start=time.perf_counter()
  def save(path,epoch):torch.save(dict(model=m.state_dict(),width=width,seed=seed,epoch=epoch,data_hash=dh,input_source_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),use_scope='Personal research only; not commercially cleared'),path)
  save(root/f'width{width}.pt',0)
  print(json.dumps(dict(seed=seed,width=width,parameters=parameters,stage='start')),flush=True)
  for epoch in range(12):
   lr=.0003*(.1+.9*.5*(1+math.cos(math.pi*epoch/11)))
   for g in opt.param_groups:g['lr']=lr
   m.train();sums=0.;x,y,*_=data['train']
   for _ in range(104):
    ids=h.style_batch(pools,32,rng);z=m(x[ids]);loss=F.cross_entropy(z[0],y[ids,0])+.25*sum(F.cross_entropy(a,y[ids,j]) for j,a in enumerate(z[1:],1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();sums+=float(loss.detach())
    for style in counts:counts[style]+=32
   val=h.evaluate(m,data['validation'],rows['validation']);selected=val['macro_style_pitch_nll']<best
   if selected:best=val['macro_style_pitch_nll'];save(root/f'width{width}.pt',epoch+1)
   entry=dict(epoch=epoch+1,learning_rate=lr,mean_sampled_train_event_loss=sums/104,validation_nll=val['macro_style_pitch_nll'],validation_accuracy=val['macro_style_pitch_accuracy'],selected=selected);logs.append(entry);print(json.dumps(dict(seed=seed,width=width,**entry)),flush=True)
  save(root/f'width{width}-last.pt',12)
  def assess():return dict(validation=h.evaluate(m,data['validation'],rows['validation']),test=h.evaluate(m,data['test'],rows['test']),validation_short=short.short_metrics(m,rows['validation']),raw=[dict(work=r['song_id'],result=audit.raw_rollout(m,r)) for r in prompts])
  last=assess();chosen=torch.load(root/f'width{width}.pt',weights_only=True);m.load_state_dict(chosen['model'],strict=True);selected=assess();long_x=dataset([max(rows['validation'],key=lambda r:r['context_notes'])],64)[0]
  results.append(dict(seed=seed,width=width,parameters=parameters,selected_epoch=chosen['epoch'],selected=selected,last=last,during_training_forward_benchmark=benchmark(m,long_x),logs=logs,samples_per_style=counts,training_and_evaluation_seconds=time.perf_counter()-start))
 report=dict(seed=seed,data_hash=dh,input_source_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),reference=reference,experiments=results,protocol='Pilot12epochs104updates per width; matched width80/160,depth2,head-dimension20,FF3width; common80D input embeddings copied from samev35seed,trainable bridge80->width norm-preserving initialization,normalized position-vector norms; encoders/output heads NEW in both,all trainable. Main96balanced full64-context sourceCEpitch+.25otherheads,AdamW3e-4cosine->3e-5,clip1,same sample streams. Select originalvalidationmacroNLL incl epoch0; preserve final and reference. No suffix augmentation,teacher/preference/repeat loss or decoder correction. Same update/example budget,not equal FLOPs; pilot cannot isolate every architectural factor or establish optimum convergence.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (root/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
