#!/usr/bin/env python3
"""Matched personal research: actual-past control versus pitch-only self-fed augmentation."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel,behavior_labels,self_feed_pitch
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('continue-cross-style.py'))
continuation=importlib.util.module_from_spec(spec);spec.loader.exec_module(continuation)
helper=continuation.helper


def train(folder,out,initial,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    manifest,rows,data_hash=load_data(folder);data={s:dataset(r,64) for s,r in rows.items()}
    source=torch.load(initial,weights_only=True,map_location='cpu')
    if source['seed']!=seed or source['data_hash']!=data_hash:raise ValueError('Unexpected parent')
    experiments=[]
    for probability in (0.,.25):
        torch.manual_seed(seed);model=ExposureNoteModel();missing,unexpected=model.load_state_dict(source['model'],strict=False)
        if unexpected or any(not k.startswith('behavior_heads.') for k in missing):raise ValueError('Wrong initialization')
        anchor=helper.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll']
        before=helper.evaluate(model,data['test'],rows['test']);before_feedback=helper.feedback(model,rows['test'])
        path=out/f'{seed}-{probability}.pt'
        def save(target,epoch):torch.save(dict(model=model.state_dict(),epoch=epoch,seed=seed,exposure_probability=probability,data_hash=data_hash,
                                              use_scope='Personal noncommercial mixed-source research, not commercially cleared'),target)
        save(path,0);optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01)
        pools=helper.style_pools(rows['train']);main_rng=torch.Generator().manual_seed(seed+21000);exposure_rng=torch.Generator().manual_seed(seed+24000)
        steps=math.ceil(len(rows['train'])/96);logs=[];changed=0;attempted=0;started=time.perf_counter()
        for epoch in range(3):
            model.train();x,y,*_=data['train']
            for _ in range(steps):
                idx=helper.style_batch(pools,32,main_rng)
                xx,yy,count=self_feed_pitch(model,x[idx],y[idx],probability,exposure_rng)
                attempted+=count['attempted'];changed+=count['changed']
                output,behavior=model(xx,return_behavior=True);labels=behavior_labels(xx,yy)
                loss=sum(F.cross_entropy(z,yy[:,j]) for j,z in enumerate(output))+.1*sum(F.cross_entropy(z,labels[:,j]) for j,z in enumerate(behavior))/3
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            val=helper.evaluate(model,data['validation'],rows['validation']);eligible,failed=continuation.checkpoint_gate(val,anchor,best)
            log=dict(epoch=epoch+1,validation_macro_style_nll=val['macro_style_pitch_nll'],selected_as_new_best=eligible,retention_gate_failed_domains=failed)
            logs.append(log);print(json.dumps(dict(seed=seed,exposure=probability,**log)),flush=True)
            if eligible:best=val['macro_style_pitch_nll'];save(path,epoch+1)
        save(out/f'{seed}-{probability}-last.pt',3)
        chosen=torch.load(path,weights_only=True);model.load_state_dict(chosen['model'])
        result=dict(seed=seed,exposure_probability=probability,selected_epoch=chosen['epoch'],selected_weights_updated=chosen['epoch']>0,
                    parameters=sum(p.numel() for p in model.parameters()),attempted_pitch_replacements=attempted,changed_pitch_contexts=changed,
                    before=before,after=helper.evaluate(model,data['test'],rows['test']),before_feedback=before_feedback,after_feedback=helper.feedback(model,rows['test']),
                    logs=logs,seconds=time.perf_counter()-started)
        experiments.append(result);print(json.dumps(dict(seed=seed,exposure=probability,selected_epoch=chosen['epoch'],macro=result['after']['macro_style_pitch_accuracy'])),flush=True)
    report=dict(dataset=manifest,data_hash=data_hash,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),seed=seed,
                protocol='Fixed3seeds,matched exposure0/0.25,3epochs,lr0.0001,balanced styles96,behavior auxiliary0.1in both arms; validation retention/NLLgates,epoch0fallback; all runs reported',
                auxiliary='Repeat, motion category, changed-duration/changed-gap bits derive from actual next event; redundant reweighting, not new musical structure',
                augmentation='Pitch-only self-fed LASTobserved note from model(prefix without that note); real observed timing retained; absolute true next pitch remains target',
                limitations=['Not full event autoregressive training: timing is teacher-forced in synthetic context',
                             'Modified context plus source continuation is denoising supervision, not a uniquely correct musical answer',
                             'No motive/phrase-ending ground truth invented','No hearing/Maclatency/commercial certification; reused exploratory holdouts'],
                experiments=experiments,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    a=p.parse_args();train(a.data,a.out,a.init,a.seed)
