#!/usr/bin/env python3
"""Personal research: frozen train-only verified-teacher pitch distributions to small student."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
from training.pitch_distillation import teacher_kl
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'))
continuation=importlib.util.module_from_spec(spec);spec.loader.exec_module(continuation);helper=continuation.helper


def train(folder,cache,out,initial,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    manifest,rows,data_hash=load_data(folder);data={s:dataset(r,64) for s,r in rows.items()}
    proof=json.loads((cache/'report.json').read_text());roster=json.loads((cache/'roster.json').read_text())
    if not proof['distillation_preflight_passed'] or proof['data_hash']!=data_hash or roster['data_hash']!=data_hash:raise ValueError('Teacher preflight or dataset invalid')
    if hashlib.sha256((cache/'train.npz').read_bytes()).hexdigest()!=proof['train_cache_sha256']:raise ValueError('Teacher target cache changed')
    with np.load(cache/'train.npz',allow_pickle=False) as saved:
        indices=torch.tensor(saved['indices'].copy());teacher=torch.tensor(saved['pitch_logits'].copy())
    if indices.tolist()!=roster['train_indices'] or teacher.shape!=(len(indices),128) or not torch.isfinite(teacher).all():raise ValueError('Invalid cached train targets')
    if indices.min()<0 or indices.max()>=len(rows['train']) or len(indices.unique())!=len(indices):raise ValueError('Invalid teacher train index')
    pools={style:torch.tensor([i for i,j in enumerate(indices.tolist()) if rows['train'][j]['style']==style]) for style in helper.STYLES}
    if any(len(p)==0 for p in pools.values()):raise ValueError('Missing teacher style')
    source=torch.load(initial,weights_only=True,map_location='cpu')
    if source['seed']!=seed or source['data_hash']!=data_hash:raise ValueError('Wrong warm start')
    results=[]
    for coefficient in (0.,.5):
        torch.manual_seed(seed);model=ExposureNoteModel();model.load_state_dict(source['model'])
        anchor=helper.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll']
        before=helper.evaluate(model,data['test'],rows['test']);before_feedback=helper.feedback(model,rows['test']);path=out/f'{seed}-{coefficient}.pt'
        def save(target,epoch):torch.save(dict(model=model.state_dict(),epoch=epoch,seed=seed,data_hash=data_hash,teacher_kl_coefficient=coefficient,
                                              use_scope='Personal noncommercial mixed-source distillation, not commercially cleared'),target)
        save(path,0);optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01)
        main_rng=torch.Generator().manual_seed(seed+30000);kd_rng=torch.Generator().manual_seed(seed+33000)
        main_pools=helper.style_pools(rows['train']);steps=math.ceil(len(rows['train'])/96);logs=[];started=time.perf_counter()
        for epoch in range(3):
            model.train();x,y,last,*_=data['train']
            for _ in range(steps):
                idx=helper.style_batch(main_pools,32,main_rng);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
                local=torch.cat([p[torch.randint(len(p),(16,),generator=kd_rng)] for p in pools.values()]);local=local[torch.randperm(len(local),generator=kd_rng)]
                original=indices[local];student=model(x[original])[0] # both arms execute same extra forward for matched dropout consumption
                if coefficient:loss+=coefficient*teacher_kl(student,last[original],teacher[local],temperature=2.)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            val=helper.evaluate(model,data['validation'],rows['validation']);eligible,failed=continuation.checkpoint_gate(val,anchor,best)
            entry=dict(epoch=epoch+1,validation_macro_style_nll=val['macro_style_pitch_nll'],selected_as_new_best=eligible,retention_gate_failed_domains=failed)
            logs.append(entry);print(json.dumps(dict(seed=seed,teacher_kl=coefficient,**entry)),flush=True)
            if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
        save(out/f'{seed}-{coefficient}-last.pt',3);selected=torch.load(path,weights_only=True);model.load_state_dict(selected['model'])
        result=dict(seed=seed,teacher_kl_coefficient=coefficient,selected_epoch=selected['epoch'],selected_weights_updated=selected['epoch']>0,
                    parameters=sum(p.numel() for p in model.parameters()),before=before,after=helper.evaluate(model,data['test'],rows['test']),
                    before_feedback=before_feedback,after_feedback=helper.feedback(model,rows['test']),logs=logs,seconds=time.perf_counter()-started)
        results.append(result);print(json.dumps(dict(seed=seed,teacher_kl=coefficient,selected_epoch=selected['epoch'],macro=result['after']['macro_style_pitch_accuracy'])),flush=True)
    report=dict(dataset=manifest,data_hash=data_hash,seed=seed,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),teacher_preflight=proof,
                teacher_cache_sha256=hashlib.sha256((cache/'train.npz').read_bytes()).hexdigest(),
                protocol='Fixed3seeds,matched KL0/0.5,T2,3epochs,lr0.0001,main96balanced plus48train-only teacher samples; validation retention/NLLgates; epoch0fallback',
                training_objective='Ground-truth next-event loss plus train-only teacher pitch KL; no actual next onset in teacher input',
                limitations=['Teacher pitch distribution conditional on its OWNgreedy onset,not an exact marginal over all onsets',
                             'Teacher pretraining overlap unknown; validation accuracy superiority is not musical-quality certification',
                             'Small teacher-target pilot; only student pitch head distilled,not full-event planning','No Mac latency,hearing or commercial certification'],
                experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    a=p.parse_args();train(a.data,a.cache,a.out,a.init,a.seed)
