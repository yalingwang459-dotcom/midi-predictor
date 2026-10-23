#!/usr/bin/env python3
"""Fixed three-seed matched auxiliary-supervision experiment; no deployment."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.interval_note_model import dataset,features
from training.harmony_note_model import HarmonyNoteModel,auxiliary_labels
from training.melody_policy import horizontal_stats


def metrics(model,data):
    x,y,last,previous,ids=data
    model.eval()
    with torch.inference_mode():
        output=model(x);pred=output[0].argmax(-1)-127;actual=y[:,0]-127
        result={'pitch_nll':float(F.cross_entropy(output[0],y[:,0])),
                'gap_accuracy':float((output[1].argmax(-1)==y[:,1]).float().mean()),
                'duration_accuracy':float((output[2].argmax(-1)==y[:,2]).float().mean())}
        masks={'all':torch.ones(len(x),dtype=torch.bool),'turns':actual*(last-previous)<0,'leaps':actual.abs()>=5}
        for name,mask in masks.items():
            if mask.any():result[name]={'examples':int(mask.sum()),'pitch_accuracy':float((pred[mask]==actual[mask]).float().mean())}
        result['repeat_baseline']=float((actual==0).float().mean())
        result['by_work']={}
        for work in sorted(set(ids)):
            mask=torch.tensor([i==work for i in ids])
            result['by_work'][work]=dict(examples=int(mask.sum()),pitch_accuracy=float((pred[mask]==actual[mask]).float().mean()))
        result['work_macro_pitch_accuracy']=sum(v['pitch_accuracy'] for v in result['by_work'].values())/len(result['by_work'])
    return result


def auxiliary_metrics(model,data,rows):
    model.eval();labels=auxiliary_labels(rows)
    with torch.inference_mode():
        _,outputs=model(data[0],return_auxiliary=True)
        result={}
        for j,name in enumerate(('key_tonic','key_mode','chord_root','chord_quality')):
            mask=labels[:,j]!=-100
            result[name]=None if not mask.any() else float((outputs[j].argmax(-1)[mask]==labels[:,j][mask]).float().mean())
        return result


def rollout(model):
    model.eval();result=[]
    for name,pitches in [('chromatic-down',[72,71,70]),('motif',[60,64,67,64,60,64,67]),('same',[79,79])]:
        events=[(i*12,0,p,12,80) for i,p in enumerate(pitches)]
        with torch.inference_mode():
            for _ in range(24):
                out=model(torch.tensor([features(events)]))
                p=events[-1][2]+int(out[0].argmax())-127
                gap=int(out[1][0,:49].argmax());duration=1+int(out[2][0,1:97].argmax())
                events.append((events[-1][0]+events[-1][3]+gap,0,p,duration,int(out[3].argmax())*8+4))
        result.append(dict(prompt=name,pitches=[e[2] for e in events],events=events,
                           stats=horizontal_stats([e[2] for e in events])))
    return result


def train(data_dir,out,epochs=30,initial_checkpoint=None,lr=.001):
    if out.exists() and any(out.iterdir()):raise ValueError('Output must be empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    manifest,rows,data_hash=load_data(data_dir)
    data={s:dataset(r) for s,r in rows.items()};aux=auxiliary_labels(rows['train'])
    experiments=[]
    for seed in (42,43,44):
        for weight in (0.,.2):
            torch.manual_seed(seed);model=HarmonyNoteModel()
            if initial_checkpoint:
                state=torch.load(initial_checkpoint,map_location="cpu",weights_only=True)["model"]
                missing,unexpected=model.load_state_dict(state,strict=False)
                if unexpected or any(not k.startswith("auxiliary_heads.") for k in missing):
                    raise ValueError("Unexpected pretrained model schema")
            optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
            best=float('inf');logs=[];step=0;started=time.perf_counter()
            path=out/f'seed-{seed}-aux-{weight}.pt'
            for epoch in range(epochs):
                model.train();x,y,*_=data['train'];order=torch.randperm(len(x))
                for i in range(0,len(x),64):
                    idx=order[i:i+64];outputs,analysis=model(x[idx],return_auxiliary=True)
                    loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(outputs))
                    if weight:
                        terms=[F.cross_entropy(z,aux[idx,j]) for j,z in enumerate(analysis) if (aux[idx,j]!=-100).any()]
                        if terms:loss=loss+weight*sum(terms)/len(terms)
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();step+=1
                val=metrics(model,data['validation'])
                logs.append(dict(epoch=epoch+1,step=step,validation_pitch_nll=val['pitch_nll']))
                if val['pitch_nll']<best:
                    best=val['pitch_nll'];torch.save(dict(model=model.state_dict(),epoch=epoch+1,step=step,
                        data_hash=data_hash,seed=seed,auxiliary_weight=weight),path)
            checkpoint=torch.load(path,weights_only=True);model.load_state_dict(checkpoint['model'])
            item=dict(seed=seed,auxiliary_weight=weight,selected_epoch=checkpoint['epoch'],steps=step,
                      parameters=sum(p.numel() for p in model.parameters()),test=metrics(model,data['test']),
                      auxiliary_test=auxiliary_metrics(model,data['test'],rows['test']),
                      rollouts=rollout(model),logs=logs,seconds=time.perf_counter()-started)
            experiments.append(item);print(json.dumps({k:v for k,v in item.items() if k not in ('logs','rollouts')}),flush=True)
    report=dict(dataset=manifest,data_hash=data_hash,epochs=epochs,learning_rate=lr,
        initial_checkpoint_sha256=None if initial_checkpoint is None else __import__("hashlib").sha256(Path(initial_checkpoint).read_bytes()).hexdigest(),experiments=experiments,
        protocol='Three fixed seeds, identical initialization/data/budget, aux weight0 versus0.2; validation pitch NLL selects checkpoint; test never selects model',
        input='Past notes only; no human harmony/key labels supplied as input',
        auxiliary_targets='Next-note onset key tonic/mode, chord root and quality; analysis labels from full score as supervision only',
        limitations=['Small work-separated vocal corpus, insufficient for broad composition claims',
                     'Exploratory comparison; test previously inspected in related runs, not untouched confirmatory evidence',
                     'Single-step accuracy and three diagnostic rollouts cannot certify musical quality',
                     'Velocity fixed80 in source data','No Mac latency or listening certification'],
        installed_in_desktop=False,music_quality_verified=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--init');p.add_argument('--epochs',type=int,default=30);p.add_argument('--lr',type=float,default=.001)
    a=p.parse_args();train(a.data,a.out,a.epochs,a.init,a.lr)
