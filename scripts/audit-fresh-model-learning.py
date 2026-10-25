#!/usr/bin/env python3
"""Train/validation gap and paired key-transposition diagnosis; no test tuning."""
import json,hashlib,importlib.util,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.exposure_note_model import ExposureNoteModel
from training.pitch_transposition import transpose_examples
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def choose(rows):
 picked=[]
 for style in h.STYLES:
  groups={}
  for i,r in enumerate(rows):
   if r['style']==style:groups.setdefault(r['composition_id'],[]).append(i)
  for v in groups.values():v.sort(key=lambda i:hashlib.sha256((rows[i]['song_id']+':'+str(rows[i]['source_target_start'])).encode()).hexdigest())
  count=0
  while count<64:
   changed=False
   for group in sorted(groups):
    if groups[group]:picked.append(groups[group].pop());changed=True;count+=1
    if count==64:break
   if not changed:raise ValueError('Insufficient validation')
 return picked


def main():
 torch.set_num_threads(2);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');data={s:dataset(r,64) for s,r in rows.items() if s!='test'};ids=choose(rows['validation']);paired=dataset([rows['validation'][i] for i in ids],64);x,y,last,*_=paired;eligible=torch.ones(len(x),dtype=torch.bool)
 for shift in (-5,-2,0,2,5):eligible&=transpose_examples(x,y,shift)[2]
 x=x[eligible];y=y[eligible];style=[rows['validation'][ids[i]]['style'] for i in torch.where(eligible)[0].tolist()];results=[]
 for seed in (42,43,44):
  parent=ExposureNoteModel();parent.load_state_dict(torch.load(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt',weights_only=True)['model']);models=[('parent_v20',parent)]
  for a in ('gru','attention'):
   m=FreshNoteModel(a);m.load_state_dict(torch.load(f'training/runs/fresh-note-personal-v25/{a}-{seed}/best.pt',weights_only=True)['model']);models.append((a,m))
  for architecture,m in models:
   train=h.evaluate(m,data['train'],rows['train']);validation=h.evaluate(m,data['validation'],rows['validation']);m.eval();probe=[];original=None
   with torch.inference_mode():
    for shift in (0,-5,-2,2,5):
     xx,yy,valid=transpose_examples(x,y,shift)
     if not valid.all():raise ValueError('Paired eligibility changed')
     ll=xx[torch.arange(len(xx)),(xx[:,:,2]>0).sum(-1)-1,0];pred=ll+m(xx)[0].argmax(-1)-127;actual=ll+yy[:,0]-127
     if shift==0:original=pred
     by_style={s:float((pred[torch.tensor([v==s for v in style])]==actual[torch.tensor([v==s for v in style])]).float().mean()) for s in h.STYLES}
     probe.append(dict(shift=shift,macro_pitch_accuracy=statistics.mean(by_style.values()),by_style=by_style,equivariance=float((pred==original+shift).float().mean())))
   results.append(dict(seed=seed,architecture=architecture,train=train,validation=validation,transposition=probe));print(json.dumps(dict(seed=seed,architecture=architecture,train_accuracy=train['macro_style_pitch_accuracy'],validation_accuracy=validation['macro_style_pitch_accuracy'],probes=probe)),flush=True)
 report=dict(data_hash=hash_,validation_indices=ids,eligible_paired_contexts=len(x),shifts=[-5,-2,0,2,5],results=results,scope='Paired previously inspected VALIDATIONcontext transposition,source target shifts identically; no test fitting,no invented labels or output rules; cannot isolate architecture/head/capacity/exposure causes',installed_in_desktop=False)
 Path('training/reports/fresh-model-learning-audit-v27.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
