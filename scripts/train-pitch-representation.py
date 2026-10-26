#!/usr/bin/env python3
"""Matched pitch representation comparison; identical warm encoder, both pitch heads reset."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec2=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(audit)


def validate_shared_load(result):
 if set(result.missing_keys)!={'absolute_pitch.weight','absolute_pitch.bias'} or result.unexpected_keys:raise ValueError('Shared encoder initialization mismatch')

def train(seed):
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');data={s:dataset(r,64) for s,r in rows.items()};source=Path(f'training/runs/fresh-note-personal-v25/attention-{seed}/best.pt');state=torch.load(source,weights_only=True)
 if state['data_hash']!=hash_ or state['seed']!=seed:raise ValueError('Wrong warm start')
 out=Path(f'training/runs/pitch-representation-personal-v28/seed-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);pools=h.style_pools(rows['train']);results=[]
 for arm in ('absolute','relative'):
  torch.manual_seed(seed);m=FreshNoteModel('attention',pitch_representation=arm);shared={k:v for k,v in state['model'].items() if not k.startswith('absolute_pitch.')};missing=m.load_state_dict(shared,strict=False);validate_shared_load(missing);torch.manual_seed(seed+99000);m.absolute_pitch.reset_parameters();torch.manual_seed(seed+99100);anchor=h.evaluate(m,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll'];before=h.evaluate(m,data['test'],rows['test']);opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01);rng=torch.Generator().manual_seed(seed+101000);logs=[];path=out/(arm+'.pt')
  def save(path,epoch):torch.save(dict(model=m.state_dict(),architecture='attention',pitch_representation=arm,seed=seed,epoch=epoch,data_hash=hash_,pitch_augmentation=False,use_scope='Personal noncommercial source research,not commercially cleared'),path)
  save(path,0)
  for epoch in range(8):
   lr=.0001*(1-.8*epoch/7)
   for group in opt.param_groups:group['lr']=lr
   m.train();x,y,*_=data['train']
   for _ in range(104):
    ix=h.style_batch(pools,32,rng)
    xx=x[ix]
    z=m(xx);loss=F.cross_entropy(z[0],y[ix,0])+.25*sum(F.cross_entropy(a,y[ix,j]) for j,a in enumerate(z[1:],1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   val=h.evaluate(m,data['validation'],rows['validation']);selected=val['macro_style_pitch_nll']<best;entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],validation_accuracy=val['macro_style_pitch_accuracy'],selected=selected);logs.append(entry)
   if selected:best=val['macro_style_pitch_nll'];save(path,epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(out/(arm+'-last.pt'),8);last=h.evaluate(m,data['test'],rows['test']);last_feedback=h.feedback(m,rows['test']);chosen=torch.load(path,weights_only=True);m.load_state_dict(chosen['model']);f5=next(r for r in rows['test'] if r['song_id']=='pop:428' and r['context_notes']>=20)
  results.append(dict(seed=seed,arm=arm,selected_epoch=chosen['epoch'],before=before,test=h.evaluate(m,data['test'],rows['test']),feedback=h.feedback(m,rows['test']),f5_timed=audit.raw_rollout(m,f5),unselected_last_test=last,unselected_last_feedback=last_feedback,logs=logs))
 report=dict(seed=seed,data_hash=hash_,initial_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),protocol='8epochs104updates,main96balanced,AdamW1e-4->2e-5,clip1; same warm attention encoder and event heads; BOTH pitch heads reset, absolute128 vs relative255, both normalize only128 legal MIDI pitches; matched source/dropout RNG; no augmentation; select original validation macro pitchNLL incl epoch0; raw argmax,no output rules',experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
