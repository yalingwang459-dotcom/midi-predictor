#!/usr/bin/env python3
"""Matched next-note training with/without true future-pitch auxiliary targets."""
import argparse,hashlib,importlib.util,json,sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.lookahead_note_model import LookaheadNoteModel,future_labels
spec=importlib.util.spec_from_file_location('temporal_train',Path(__file__).with_name('train-temporal-note.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def train(folder,out,initial):
    if out.exists() and any(out.iterdir()):raise ValueError('Output must be empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    manifest,rows,data_hash=load_data(folder)
    data={s:dataset(r,64) for s,r in rows.items()};future=future_labels(rows['train'])
    pretrained=torch.load(initial,weights_only=True,map_location='cpu')['model'];experiments=[]
    for seed in (42,43,44):
        for weight in (0.,.2):
            torch.manual_seed(seed);model=LookaheadNoteModel()
            missing,unexpected=model.load_state_dict(pretrained,strict=False)
            if unexpected or any(not k.startswith(('future_heads.','meter.','phase.','timing_projection.')) for k in missing):raise ValueError('Invalid initial model schema')
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
            best=float('inf');logs=[];path=out/f'{seed}-{weight}.pt';started=time.perf_counter()
            for epoch in range(12):
                model.train();x,y,*_=data['train'];order=torch.randperm(len(x))
                for i in range(0,len(x),64):
                    idx=order[i:i+64];outputs,predictions=model(x[idx],return_future=True)
                    loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(outputs))
                    if weight:
                        terms=[F.cross_entropy(z,future[idx,j]) for j,z in enumerate(predictions) if (future[idx,j]!=-100).any()]
                        if terms:loss=loss+weight*sum(terms)/len(terms)
                    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                val=helper.helper.metrics(model,data['validation'])['pitch_nll'];logs.append(dict(epoch=epoch+1,validation_pitch_nll=val))
                if val<best:
                    best=val;torch.save(dict(model=model.state_dict(),epoch=epoch+1,seed=seed,weight=weight,data_hash=data_hash),path)
            checkpoint=torch.load(path,weights_only=True);model.load_state_dict(checkpoint['model'])
            result=dict(seed=seed,future_weight=weight,selected_epoch=checkpoint['epoch'],parameters=sum(p.numel() for p in model.parameters()),
                        test=helper.helper.metrics(model,data['test']),rollouts=helper.rollout(model,64),
                        source_rollouts=helper.source_rollouts(model,64,rows['test']),logs=logs,seconds=time.perf_counter()-started)
            experiments.append(result);print(json.dumps({k:v for k,v in result.items() if k not in ('logs','rollouts','source_rollouts')}),flush=True)
    summary={str(w):dict(pitch_accuracy=statistics.mean(e['test']['all']['pitch_accuracy'] for e in experiments if e['future_weight']==w),
                        work_macro=statistics.mean(e['test']['work_macro_pitch_accuracy'] for e in experiments if e['future_weight']==w)) for w in (0.,.2)}
    report=dict(dataset=manifest,data_hash=data_hash,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
                protocol='Fixed3seeds,matched future weight0/0.2,12epochs,batch64,lr0.0003,validation pitch NLL selects checkpoint; all seeds reported',
                output='One next-note event; training-only extra heads predict2nd/3rd/4th future pitch displacement from last observed pitch',
                future_label_coverage=[int((future[:,i]!=-100).sum()) for i in range(3)],
                causality='Future score notes are output supervision only; boundaries checked through exact performed-note successors; no future timing in inputs',
                limitations=['This is short-horizon self-supervision, not explicit phrase or cadence labels',
                             'Reused small corpus; exploratory, not untouched benchmark','No Mac latency or listening verification'],
                experiments=experiments,summary=summary,installed_in_desktop=False,music_quality_verified=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',required=True)
    a=p.parse_args();train(a.data,a.out,a.init)
