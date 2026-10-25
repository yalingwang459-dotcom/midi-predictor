#!/usr/bin/env python3
"""Matched retention training with verified teacher labels on changed training contexts."""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
import numpy as np
from torch.nn import functional as F
from training.train import load_data
from training.repertoire_expansion import validate_expansion
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
from training.retention_distillation import classical_pools,rehearsal_batch,cache_parent,retention_loss
from training.repeat_unlikelihood import repeat_diagnostics
from training.generated_teacher_context import validate_generated_cache
from training.pitch_distillation import teacher_kl
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);h=c.helper


def train(parent,expanded,initial,out,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    old,old_rows,old_hash=load_data(parent);new,new_rows,new_hash=load_data(expanded)
    validate_expansion(old,new,old_rows,new_rows,old_hash)
    source=torch.load(initial,weights_only=True,map_location='cpu')
    if source['seed']!=seed or source['data_hash']!=new_hash:raise ValueError('Wrong initial model')
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    evaluation={s:dataset(old_rows[s],64) for s in ('validation','test')};results=[]
    rehearsal_rows=[r for r in old_rows['train'] if r['style']=='classical'];rehearsal=dataset(rehearsal_rows,64);rp=classical_pools(rehearsal_rows)
    parent_model=ExposureNoteModel();parent_model.load_state_dict(source['model']);parent_model.requires_grad_(False)
    cached=cache_parent(parent_model,rehearsal[0],rehearsal[2]);cache_hash=hashlib.sha256(cached.numpy().tobytes()).hexdigest()
    cache=Path('training/data/generated-teacher-personal-v20')
    proof=json.loads((cache/'report.json').read_text());roster=json.loads((cache/'roster.json').read_text())
    cache_hash=hashlib.sha256((cache/'train.npz').read_bytes()).hexdigest()
    if not proof['preflight_passed'] or proof['data_hash']!=new_hash or roster['data_hash']!=new_hash or cache_hash!=proof['cache_sha256']:raise ValueError('Unverified generated teacher cache')
    with np.load(cache/'train.npz',allow_pickle=False) as a:
        gi=a['indices'].tolist();gx=torch.tensor(a['x'].copy());gl=torch.tensor(a['last'].copy());gt=torch.tensor(a['teacher_logits'].copy())
    if gi!=roster['indices']:raise ValueError('Teacher roster changed')
    validate_generated_cache(new_rows['train'],gi,gx,gl,gt,roster['styles'])
    gp={s:torch.tensor([j for j,i in enumerate(gi) if new_rows['train'][i]['style']==s]) for s in h.STYLES}
    if any(len(v)!=96 for v in gp.values()):raise ValueError('Expected96generated train contexts per style')
    for arm,generated_teacher_weight in (('control',0.),('teacher',1.)):

        coefficient=4.
        rows=new_rows
        torch.manual_seed(seed);model=ExposureNoteModel();model.load_state_dict(source['model'])
        anchor=h.evaluate(model,evaluation['validation'],old_rows['validation']);best=anchor['macro_style_pitch_nll']
        before=h.evaluate(model,evaluation['test'],old_rows['test']);before_feedback=h.feedback(model,old_rows['test']);before_repeat=repeat_diagnostics(model,evaluation['test'])
        train_data=dataset(rows['train'],64);pools=h.style_pools(rows['train']);rng=torch.Generator().manual_seed(seed+61000);replay_rng=torch.Generator().manual_seed(seed+62000)
        teacher_rng=torch.Generator().manual_seed(seed+63000)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01);logs=[];started=time.perf_counter()
        def save(path,epoch):torch.save(dict(model=model.state_dict(),seed=seed,epoch=epoch,data_hash=new_hash,retention_coefficient=coefficient,generated_teacher_weight=generated_teacher_weight,
                                              use_scope='Personal noncommercial mixed-source research; not commercially cleared'),path)
        path=out/(arm+'.pt');save(path,0)
        for epoch in range(3):
            model.train();x,y,*_=train_data
            for _ in range(104):
                idx=h.style_batch(pools,32,rng);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
                ki=h.style_batch(gp,8,teacher_rng);kz=model(gx[ki])[0] # identical extra forward in both arms
                if generated_teacher_weight:loss+=generated_teacher_weight*teacher_kl(kz,gl[ki],gt[ki],temperature=2.)
                ri=rehearsal_batch(rp,replay_rng);rz=model(rehearsal[0][ri])[0] # both arms consume the same dropout stream
                if coefficient:loss+=coefficient*retention_loss(rz,rehearsal[2][ri],cached[ri])
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            val=h.evaluate(model,evaluation['validation'],old_rows['validation']);eligible,failed=c.checkpoint_gate(val,anchor,best)
            entry=dict(epoch=epoch+1,validation_nll=val['macro_style_pitch_nll'],selected=eligible,failed_retention_domains=failed,classical_validation_nll={d:val['by_domain'][d]['pitch_nll'] for d in rp});logs.append(entry)
            if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
            print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
        save(out/(arm+'-last.pt'),3);last=h.evaluate(model,evaluation['test'],old_rows['test']);last_feedback=h.feedback(model,old_rows['test'])
        selected=torch.load(path,weights_only=True);model.load_state_dict(selected['model'])
        results.append(dict(seed=seed,arm=arm,retention_coefficient=coefficient,selected_epoch=selected['epoch'],parameters=sum(p.numel() for p in model.parameters()),before=before,
                            after=h.evaluate(model,evaluation['test'],old_rows['test']),before_feedback=before_feedback,after_feedback=h.feedback(model,old_rows['test']),
                            unselected_last=last,unselected_last_feedback=last_feedback,before_repeat=before_repeat,after_repeat=repeat_diagnostics(model,evaluation['test']),generated_teacher_weight=generated_teacher_weight,logs=logs,seconds=time.perf_counter()-started,
                            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report=dict(seed=seed,parent_data_hash=old_hash,expanded_data_hash=new_hash,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),parent_logits_sha256=hashlib.sha256(cached.numpy().tobytes()).hexdigest(),generated_teacher_cache_sha256=cache_hash,teacher_proof=proof,rehearsal_samples=len(rehearsal_rows),
                protocol='3seeds,expanded data,retentionKL4both,T2,48classical rehearsal; verified SkyTNT KL0vs1on24balanced cached changed TRAINcontexts;312updates,main96balanced,lr0.0001; matched sampling/dropout,unchanged validation gates incl epoch0; NOloop_guard during evaluation',
                total_updates_per_run=312,presentations_per_style_per_run=9984,experiments=results,
                installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--expanded',type=Path,required=True);p.add_argument('--init',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    a=p.parse_args();train(a.parent,a.expanded,a.init,a.out,a.seed)
