#!/usr/bin/env python3
"""Full predictor replacement: matched new GRU/attention encoders and absolute pitch heads."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.exposure_note_model import ExposureNoteModel
from training.repeat_unlikelihood import repeat_diagnostics
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def train(seed,architecture):
 torch.set_num_threads(1);manifest,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');data={s:dataset(r,64) for s,r in rows.items()};out=Path(f'training/runs/fresh-note-personal-v25/{architecture}-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);initial=Path(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt');state=torch.load(initial,weights_only=True)
 if state['seed']!=seed or state['data_hash']!=hash_:raise ValueError('Wrong source embedding checkpoint')
 parent=ExposureNoteModel();parent.load_state_dict(state['model']);parent.eval();parent_val=h.evaluate(parent,data['validation'],rows['validation']);reference=h.evaluate(parent,data['test'],rows['test']);parent_feedback=h.feedback(parent,rows['test'])
 torch.manual_seed(seed);model=FreshNoteModel(architecture,state['model']);opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);pools=h.style_pools(rows['train']);rng=torch.Generator().manual_seed(seed+81000);best=float('inf');logs=[];started=time.perf_counter();path=out/'best.pt'
 for epoch in range(24):
  lr=.0003*(.1+.9*.5*(1+math.cos(math.pi*epoch/23)))
  for group in opt.param_groups:group['lr']=lr
  model.train();x,y,*_=data['train']
  for _ in range(104):
   idx=h.style_batch(pools,32,rng);z=model(x[idx]);loss=F.cross_entropy(z[0],y[idx,0])+.25*sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z[1:],1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  val=h.evaluate(model,data['validation'],rows['validation']);value=val['macro_style_pitch_nll'];selected=value<best
  def save(p):torch.save(dict(model=model.state_dict(),architecture=architecture,seed=seed,epoch=epoch+1,data_hash=hash_,use_scope='Personal noncommercial research; not commercially cleared'),p)
  if selected:best=value;save(path)
  entry=dict(epoch=epoch+1,lr=lr,validation_nll=value,validation_accuracy=val['macro_style_pitch_accuracy'],selected=selected);logs.append(entry);print(json.dumps(dict(architecture=architecture,seed=seed,**entry)),flush=True)
 save(out/'last.pt');last_test=h.evaluate(model,data['test'],rows['test']);last_feedback=h.feedback(model,rows['test']);chosen=torch.load(path,weights_only=True);model.load_state_dict(chosen['model']);validation=h.evaluate(model,data['validation'],rows['validation'])
 retention={d:validation['by_domain'][d]['pitch_nll']<=parent_val['by_domain'][d]['pitch_nll']+1e-6 for d in ('classical_piano','classical_quartet')}
 report=dict(seed=seed,architecture=architecture,data_hash=hash_,initial_input_embedding_source_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in model.parameters()),selected_epoch=chosen['epoch'],logs=logs,reference=reference,reference_feedback=parent_feedback,validation=validation,parent_validation=parent_val,parent_retention_gate=retention,
             test=h.evaluate(model,data['test'],rows['test']),feedback=h.feedback(model,rows['test']),repeat_diagnostics=repeat_diagnostics(model,data['test']),unselected_last_test=last_test,unselected_last_feedback=last_feedback,
             protocol='24epochs104updates,main96balanced,AdamW3e-4cosine->3e-5,clip1,pitchCE+0.25otherheads; shared pretrained input embeddings ONLY,all weights trainable,new encoder/new absolute-pitch head; select minmacro validationNLL,compare parentretention separately; no output correction/teacher/repeat loss/guard/sampling',seconds=time.perf_counter()-started,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);p.add_argument('--architecture',choices=('gru','attention'),required=True);a=p.parse_args();train(a.seed,a.architecture)
