#!/usr/bin/env python3
"""Warm-start personal mixed-style research, with replay and validation-only retention gates."""
import argparse,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.phrase_distance_model import PhraseDistanceModel
spec=importlib.util.spec_from_file_location('cross_style_train',Path(__file__).with_name('train-cross-style.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
DOMAINS=('classical_piano','classical_quartet')


def checkpoint_gate(validation,anchor,best_value):
    worsened=[d for d in DOMAINS if validation['by_domain'][d]['pitch_nll']>anchor['by_domain'][d]['pitch_nll']+1e-6]
    return not worsened and validation['macro_style_pitch_nll']<best_value-1e-9,worsened


def train(folder,out,initial,seed,epochs=6,lr=.0001):
    if epochs<1 or lr<=0:raise ValueError('Invalid training budget')
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(seed)
    manifest,rows,data_hash=load_data(folder);data={s:dataset(r,64) for s,r in rows.items()}
    checkpoint=torch.load(initial,weights_only=True,map_location='cpu')
    if checkpoint['seed']!=seed or checkpoint['data_hash']!=manifest['parent_manifest_sha256']:raise ValueError('Unexpected parent checkpoint')
    model=PhraseDistanceModel();model.load_state_dict(checkpoint['model'])
    before=helper.evaluate(model,data['test'],rows['test']);before_feedback=helper.feedback(model,rows['test'])
    anchor=helper.evaluate(model,data['validation'],rows['validation']);best=anchor['macro_style_pitch_nll']
    def save(path,epoch):
        torch.save(dict(model=model.state_dict(),epoch=epoch,seed=seed,data_hash=data_hash,
                        use_scope='Personal noncommercial mixed-source research; not commercially cleared'),path)
    save(out/'best.pt',0) # an actual unchanged parent is a candidate, never force a worse epoch
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    pools=helper.style_pools(rows['train']);generator=torch.Generator().manual_seed(seed+18000)
    steps_per_epoch=math.ceil(len(rows['train'])/96);logs=[];started=time.perf_counter()
    for epoch in range(epochs):
        model.train();x,y,*_=data['train']
        for _ in range(steps_per_epoch):
            idx=helper.style_batch(pools,32,generator);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        validation=helper.evaluate(model,data['validation'],rows['validation']);eligible,worsened=checkpoint_gate(validation,anchor,best)
        entry=dict(epoch=epoch+1,validation_macro_style_nll=validation['macro_style_pitch_nll'],
                   classical_validation_nll={d:validation['by_domain'][d]['pitch_nll'] for d in DOMAINS},
                   selected_as_new_best=eligible,retention_gate_failed_domains=worsened)
        logs.append(entry);print(json.dumps(entry),flush=True)
        if eligible:best=validation['macro_style_pitch_nll'];save(out/'best.pt',epoch+1)
    save(out/'last.pt',epochs)
    selected=torch.load(out/'best.pt',weights_only=True);model.load_state_dict(selected['model'])
    after=helper.evaluate(model,data['test'],rows['test']);after_feedback=helper.feedback(model,rows['test'])
    report=dict(dataset=manifest,data_hash=data_hash,seed=seed,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
                initial_validation=anchor,selected_epoch=selected['epoch'],selected_weights_updated=selected['epoch']>0,
                parameters=sum(p.numel() for p in model.parameters()),
                protocol=f'Warm-start weights, new AdamW optimizer, fixed{epochs}epochs,lr{lr},style-balanced96,32each,validation retention checks and macro-style NLL selection; unchanged epoch0 included',
                retention_gate='Both classical_piano and classical_quartet validation pitch NLL must not exceed warm-start anchors (+1e-6 numerical tolerance); no test-selected checkpoint',
                epochs=epochs,learning_rate=lr,steps=steps_per_epoch*epochs,samples_per_style=steps_per_epoch*epochs*32,
                training_objective='One next-note event; no style oracle or fabricated phrase targets',
                before=before,after=after,before_feedback=before_feedback,after_feedback=after_feedback,logs=logs,seconds=time.perf_counter()-started,
                training_performed=True,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(seed=seed,selected_epoch=selected['epoch'],before=before['macro_style_pitch_accuracy'],after=after['macro_style_pitch_accuracy'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--epochs',type=int,default=6);p.add_argument('--lr',type=float,default=.0001)
    a=p.parse_args();train(a.data,a.out,a.init,a.seed,a.epochs,a.lr)
