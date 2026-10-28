#!/usr/bin/env python3
"""Matched normalized relative versus absolute trajectory margins, continued from v33."""
import argparse,collections,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.trajectory_contrast import build_pairs,trajectory_scores
from training.trajectory_margin import margin_loss
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec2=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(audit)


def choose(rows):
 result=[]
 for style in h.STYLES:
  works=collections.defaultdict(list)
  for i,r in enumerate(rows):
   if r['style']==style and r['context_notes']>24:works[r['song_id']].append(i)
  for ids in works.values():ids.sort(key=lambda i:hashlib.sha256(f"{rows[i]['song_id']}:{rows[i]['source_target_start']}".encode()).hexdigest())
  order=sorted(works,key=lambda w:hashlib.sha256(w.encode()).hexdigest());selected=[];depth=0
  while len(selected)<256:
   added=False
   for w in order:
    if depth<len(works[w]):selected.append(works[w][depth]);added=True
    if len(selected)==256:break
   if not added:raise ValueError('Insufficient TRAIN histories')
   depth+=1
  result.extend(selected)
 return result


def train(seed):
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/source-integrity-personal-v29');source=Path(f'training/runs/trajectory-refresh-personal-v33/seed-{seed}/refreshed-last.pt');state=torch.load(source,weights_only=True)
 if state['data_hash']!=hash_ or state['seed']!=seed:raise ValueError('Wrong warm start')
 out=Path(f'training/runs/trajectory-margin-personal-v35/seed-{seed}')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True);data={s:dataset(r,64) for s,r in rows.items()};indices=choose(rows['train']);pair_rows=[rows['train'][i] for i in indices];xx=dataset(pair_rows,64)[0];reference=FreshNoteModel();reference.load_state_dict(state['model']);reference.requires_grad_(False);cache_parts=[]
 for i in range(0,len(xx),24):cache_parts.append(build_pairs(reference,xx[i:i+24],24))
 cache={k:torch.cat([c[k] for c in cache_parts]) for k in cache_parts[0]};rp=[];rn=[]
 with torch.no_grad():
  for i in range(0,len(xx),8):rp.append(trajectory_scores(reference,cache['positive_states'][i:i+8],cache['positive_labels'][i:i+8])[0]);rn.append(trajectory_scores(reference,cache['negative_states'][i:i+8],cache['negative_labels'][i:i+8])[0])
 cache.update(ref_positive=torch.cat(rp),ref_negative=torch.cat(rn));torch.save(dict(data_hash=hash_,indices=indices,**cache),out/'pairs.pt');pools=h.style_pools(rows['train']);pp=h.style_pools(pair_rows);results=[]
 print(json.dumps(dict(seed=seed,pairs=len(indices),source_same_pitch_steps=int((cache['positive_labels'][:,:,0]==127).sum()),stage='cache_ready')),flush=True)
 base_cache=cache
 for arm,weight in (('relative',.2),('absolute',.2)):
  torch.manual_seed(seed);m=FreshNoteModel();m.load_state_dict(state['model']);anchor=h.evaluate(m,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll'];opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01);rng=torch.Generator().manual_seed(seed+121000);pair_rng=torch.Generator().manual_seed(seed+122000);logs=[];path=out/(arm+'.pt')
  def save(path,epoch):torch.save(dict(model=m.state_dict(),seed=seed,epoch=epoch,data_hash=hash_,contrast_weight=weight,beta=1.,margin_steps=24,margin_reference=(arm=='relative'),positive_imitation_weight=.25,use_scope='Personal research only,not commercially cleared'),path)
  save(path,0)
  initial_cache=base_cache
  for epoch in range(4):
   cache=initial_cache
   if epoch>0:
    parts=[build_pairs(m,xx[i:i+24],24) for i in range(0,len(xx),24)]
    cache={k:torch.cat([c[k] for c in parts]) for k in parts[0]};rp=[];rn=[]
    with torch.no_grad():
     for i in range(0,len(xx),8):
      rp.append(trajectory_scores(reference,cache['positive_states'][i:i+8],cache['positive_labels'][i:i+8])[0]);rn.append(trajectory_scores(reference,cache['negative_states'][i:i+8],cache['negative_labels'][i:i+8])[0])
    cache.update(ref_positive=torch.cat(rp),ref_negative=torch.cat(rn))
    torch.save(dict(data_hash=hash_,indices=indices,epoch=epoch,**cache),out/f'{arm}-pairs-epoch-{epoch}.pt')
   for group in opt.param_groups:group['lr']=.0001*(1-.8*epoch/3)
   m.train();x,y,*_=data['train'];sums=collections.Counter()
   for _ in range(104):
    ids=h.style_batch(pools,32,rng);z=m(x[ids]);main=F.cross_entropy(z[0],y[ids,0])+.25*sum(F.cross_entropy(a,y[ids,j]) for j,a in enumerate(z[1:],1));pi=h.style_batch(pp,1,pair_rng);positive,imitation=trajectory_scores(m,cache['positive_states'][pi],cache['positive_labels'][pi]);negative,_=trajectory_scores(m,cache['negative_states'][pi],cache['negative_labels'][pi]);pair_loss=margin_loss(positive,negative,24,cache['ref_positive'][pi] if arm=='relative' else None,cache['ref_negative'][pi] if arm=='relative' else None);loss=main+.25*imitation.mean()+weight*pair_loss
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();sums['contrast_loss']+=float(pair_loss.detach());sums['relative_score_margin']+=float(((positive-negative)-(cache['ref_positive'][pi]-cache['ref_negative'][pi])).detach().mean())
   val=h.evaluate(m,data['validation'],rows['validation']);selected=val['macro_style_pitch_nll']<best;entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],validation_accuracy=val['macro_style_pitch_accuracy'],selected=selected,mean_contrast_loss=sums['contrast_loss']/104,mean_relative_score_margin=sums['relative_score_margin']/104);logs.append(entry)
   if selected:best=val['macro_style_pitch_nll'];save(path,epoch+1)
   print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
  save(out/(arm+'-last.pt'),4);last=h.evaluate(m,data['test'],rows['test']);chosen=torch.load(path,weights_only=True);m.load_state_dict(chosen['model']);f5=next(r for r in rows['test'] if r['song_id']=='pop:428' and r['context_notes']>=20)
  results.append(dict(seed=seed,arm=arm,selected_epoch=chosen['epoch'],test=h.evaluate(m,data['test'],rows['test']),f5_timed=audit.raw_rollout(m,f5),unselected_last_test=last,logs=logs))
 report=dict(seed=seed,data_hash=hash_,initial_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),protocol='4epochs104updates;main96balanced next-eventCE(pitch+.25otherheads);pair3balanced,24events,positiveCE.25botharms;both arms weight.2,normalized joint margin/24 with beta1; relative subtracts frozen v33-final reference margin,absolute does not;both refresh each epoch;v33-refreshed-final warm start; TRAIN-only pairs256/style chosen work-round-robin before generation;all parameters trainable,AdamW1e-4->2e-5,clip1;matched sampling/main dropout,trajectory dropout disabled with gradients;validation macro pitchNLL selection incl epoch0;raw argmax,no inference correction',cache=dict(indices=indices,pairs=len(indices),source_same_pitch_steps=int((cache['positive_labels'][:,:,0]==127).sum()),sha256=hashlib.sha256((out/'pairs.pt').read_bytes()).hexdigest(),selection='Source-based only,no generated quality or repetition filters;source preferred as a weak corpus proxy,not human preference'),experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);train(p.parse_args().seed)
