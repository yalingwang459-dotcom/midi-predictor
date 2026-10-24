#!/usr/bin/env python3
"""Personal capacity ablation: same frozen base, residual128vs256, same teacher targets."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.residual_note_student import ResidualNoteStudent
from training.pitch_distillation import teacher_kl
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'))
continuation=importlib.util.module_from_spec(spec);spec.loader.exec_module(continuation);helper=continuation.helper


def train(folder,cache,out,initial,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    manifest,rows,data_hash=load_data(folder);data={s:dataset(r,64) for s,r in rows.items()}
    proof=json.loads((cache/'report.json').read_text());roster=json.loads((cache/'roster.json').read_text())
    cache_hash=hashlib.sha256((cache/'train.npz').read_bytes()).hexdigest()
    if not proof['distillation_preflight_passed'] or proof['data_hash']!=data_hash or cache_hash!=proof['train_cache_sha256']:raise ValueError('Teacher/data mismatch')
    with np.load(cache/'train.npz',allow_pickle=False) as saved:indices=torch.tensor(saved['indices'].copy());teacher=torch.tensor(saved['pitch_logits'].copy())
    if indices.tolist()!=roster['train_indices'] or teacher.shape!=(len(indices),128) or not torch.isfinite(teacher).all():raise ValueError('Bad train teacher cache')
    if indices.min()<0 or indices.max()>=len(rows['train']) or len(indices.unique())!=len(indices):raise ValueError('Bad teacher indices')
    pools={s:torch.tensor([i for i,j in enumerate(indices.tolist()) if rows['train'][j]['style']==s]) for s in helper.STYLES}
    if any(len(p)==0 for p in pools.values()):raise ValueError('Missing teacher repertoire')
    source=torch.load(initial,weights_only=True,map_location='cpu')
    if source['seed']!=seed or source['data_hash']!=data_hash:raise ValueError('Wrong warm start')
    results=[]
    for width in (128,256):
        torch.manual_seed(seed);model=ResidualNoteStudent(source['model'],width)
        anchor=helper.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll']
        before=helper.evaluate(model,data['test'],rows['test']);before_feedback=helper.feedback(model,rows['test']);path=out/f'{seed}-{width}.pt'
        def save(target,epoch):torch.save(dict(model=model.state_dict(),config=dict(hidden=width),epoch=epoch,seed=seed,data_hash=data_hash,
                                              use_scope='Personal noncommercial mixed-source residual student, not commercially cleared'),target)
        save(path,0);optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0003,weight_decay=.01)
        main_rng=torch.Generator().manual_seed(seed+36000);kd_rng=torch.Generator().manual_seed(seed+39000);main_pools=helper.style_pools(rows['train'])
        steps=math.ceil(len(rows['train'])/96);logs=[];started=time.perf_counter()
        for epoch in range(4):
            model.train();x,y,last,*_=data['train']
            for _ in range(steps):
                idx=helper.style_batch(main_pools,32,main_rng);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
                local=torch.cat([p[torch.randint(len(p),(16,),generator=kd_rng)] for p in pools.values()]);local=local[torch.randperm(len(local),generator=kd_rng)]
                original=indices[local];soft=model(x[original])[0];loss+=.5*teacher_kl(soft,last[original],teacher[local],temperature=2.)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            val=helper.evaluate(model,data['validation'],rows['validation']);eligible,failed=continuation.checkpoint_gate(val,anchor,best)
            entry=dict(epoch=epoch+1,validation_macro_style_nll=val['macro_style_pitch_nll'],selected_as_new_best=eligible,retention_gate_failed_domains=failed)
            logs.append(entry);print(json.dumps(dict(seed=seed,hidden=width,**entry)),flush=True)
            if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
        save(out/f'{seed}-{width}-last.pt',4);selected=torch.load(path,weights_only=True);model.load_state_dict(selected['model'])
        result=dict(seed=seed,hidden=width,selected_epoch=selected['epoch'],parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),before=before,after=helper.evaluate(model,data['test'],rows['test']),
                    before_feedback=before_feedback,after_feedback=helper.feedback(model,rows['test']),logs=logs,seconds=time.perf_counter()-started)
        results.append(result);print(json.dumps(dict(seed=seed,hidden=width,selected_epoch=selected['epoch'],macro=result['after']['macro_style_pitch_accuracy'])),flush=True)
    report=dict(dataset=manifest,data_hash=data_hash,seed=seed,initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),teacher_cache_sha256=cache_hash,
                protocol='Fixed3seeds,residual128vs256,4epochs,lr0.0003,main96plusKD48,T2,KL0.5,same data order; validation retention/NLLgates,epoch0fallback',
                architecture='Frozen original student and embeddings; two-layer residual GRU and zero-initialized event heads; no random replacement of base knowledge',
                limitations=['Larger residual branch also has a different random initialization; no causal proof from one seed',
                             'Only1152teacher targets,source melodic role and genre coverage still limited','No Mac latency,hearing or commercial certification'],
                experiments=results,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--cache',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--init',required=True,type=Path);p.add_argument('--seed',required=True,type=int,choices=(42,43,44))
    a=p.parse_args();train(a.data,a.cache,a.out,a.init,a.seed)
