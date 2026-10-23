#!/usr/bin/env python3
"""Exploratory validation-only score gate; not musical closure or global boundary detection."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.phrase_distance_model import PhraseDistanceModel


def select_threshold(scores,truth,min_precision=.5,min_predictions=10):
    order=torch.argsort(scores,descending=True);ranked=scores[order];actual=truth[order].long()
    tp=actual.cumsum(0);count=torch.arange(1,len(scores)+1);precision=tp/count
    ends=torch.cat((ranked[:-1]!=ranked[1:],torch.tensor([True])))
    possible=torch.where(ends & (count>=min_predictions) & (precision>=min_precision))[0].tolist()
    if not possible:return None
    best=max(possible,key=lambda i:(int(tp[i]),float(precision[i]),float(ranked[i])))
    return float(ranked[best])


def assess(scores,truth,threshold):
    predicted=torch.zeros(len(scores),dtype=torch.bool) if threshold is None else scores>=threshold
    tp=int((predicted & truth).sum());n=int(predicted.sum());positives=int(truth.sum())
    return dict(examples=len(scores),actual_endings=positives,predicted_endings=n,true_positives=tp,
                precision=None if n==0 else tp/n,recall=0. if positives==0 else tp/positives)


def scores(model,rows):
    x,*_=dataset(rows,64);labels=torch.tensor([r['phrase_distance'] for r in rows]);result=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),256):
            _,heads=model(x[i:i+256],return_labels=True);result.extend(heads[0].softmax(-1)[:,0].tolist())
    known=labels>=0
    return torch.tensor(result)[known],(labels[known]==0)


def calibrate(runs,data,output):
    manifest,rows,data_hash=load_data(data);torch.set_num_threads(1);results=[]
    for seed in (42,43,44):
        checkpoint=torch.load(runs/f'seed-{seed}'/f'{seed}-0.2.pt',weights_only=True)
        if checkpoint['data_hash']!=data_hash:raise ValueError('Changed dataset')
        model=PhraseDistanceModel();model.load_state_dict(checkpoint['model'])
        vs,vt=scores(model,rows['validation']);threshold=select_threshold(vs,vt)
        ts,tt=scores(model,rows['test'])
        results.append(dict(seed=seed,threshold=threshold,validation=assess(vs,vt,threshold),test=assess(ts,tt,threshold),
                            decision='abstain: no qualifying validation score threshold' if threshold is None else 'validation threshold only; not deployment approval'))
    report=dict(data_hash=data_hash,license=manifest['license'],protocol='For each fixed seed choose raw end-score threshold on validation only: precision>=0.5,at least10predictions,max true-positive coverage;never select by test; ties cannot split',
                score_is_calibrated_probability=False,scope='Known accepted phrase spans only; not arbitrary/unknown regions',
                exploratory_note='Gate design follows prior inspected failure; reused test is not untouched confirmation',
                results=results,installed_in_desktop=False,music_quality_verified=False)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('data',type=Path);p.add_argument('output',type=Path);a=p.parse_args();calibrate(a.runs,a.data,a.output)
