#!/usr/bin/env python3
"""Matched update budget: existing vs expanded training works, fixed compact model."""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.repertoire_expansion import validate_expansion
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);h=c.helper


def train(parent,expanded,initial,out,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    old,old_rows,old_hash=load_data(parent);new,new_rows,new_hash=load_data(expanded)
    validate_expansion(old,new,old_rows,new_rows,old_hash)
    source=torch.load(initial,weights_only=True,map_location='cpu')
    if source['seed']!=seed or source['data_hash']!=old_hash:raise ValueError('Wrong initial model')
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    evaluation={s:dataset(old_rows[s],64) for s in ('validation','test')};results=[]
    for arm,rows in (('control',old_rows),('expanded',new_rows)):
        torch.manual_seed(seed);model=ExposureNoteModel();model.load_state_dict(source['model'])
        anchor=h.evaluate(model,evaluation['validation'],old_rows['validation']);best=anchor['macro_style_pitch_nll']
        before=h.evaluate(model,evaluation['test'],old_rows['test']);before_feedback=h.feedback(model,old_rows['test'])
        train_data=dataset(rows['train'],64);pools=h.style_pools(rows['train']);rng=torch.Generator().manual_seed(seed+41000)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01);logs=[];started=time.perf_counter()
        def save(path,epoch):torch.save(dict(model=model.state_dict(),seed=seed,epoch=epoch,data_hash=new_hash if arm=='expanded' else old_hash,
                                              use_scope='Personal noncommercial mixed-source research; not commercially cleared'),path)
        path=out/(arm+'.pt');save(path,0)
        for epoch in range(3):
            model.train();x,y,*_=train_data
            for _ in range(104):
                idx=h.style_batch(pools,32,rng);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            val=h.evaluate(model,evaluation['validation'],old_rows['validation']);eligible,failed=c.checkpoint_gate(val,anchor,best)
            entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],selected=eligible,failed_retention_domains=failed);logs.append(entry)
            if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
            print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
        save(out/(arm+'-last.pt'),3);last=h.evaluate(model,evaluation['test'],old_rows['test']);last_feedback=h.feedback(model,old_rows['test'])
        selected=torch.load(path,weights_only=True);model.load_state_dict(selected['model'])
        results.append(dict(seed=seed,arm=arm,selected_epoch=selected['epoch'],parameters=sum(p.numel() for p in model.parameters()),before=before,
                            after=h.evaluate(model,evaluation['test'],old_rows['test']),before_feedback=before_feedback,after_feedback=h.feedback(model,old_rows['test']),
                            unselected_last=last,unselected_last_feedback=last_feedback,logs=logs,seconds=time.perf_counter()-started,
                            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report=dict(seed=seed,parent_data_hash=old_hash,expanded_data_hash=new_hash,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
                protocol='3seeds,control vs expanded,3epochs104updates each,96balanced,lr0.0001,noKD; same compact model/dropout seed; validation retention and NLL gates incl epoch0',
                total_updates_per_run=312,presentations_per_style_per_run=9984,experiments=results,
                installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--expanded',type=Path,required=True);p.add_argument('--init',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    a=p.parse_args();train(a.parent,a.expanded,a.init,a.out,a.seed)
