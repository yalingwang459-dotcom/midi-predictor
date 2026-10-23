#!/usr/bin/env python3
"""Merge predeclared seed shards and add descriptive known-span phase diagnostics."""
import argparse,importlib.util,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.phrase_distance_model import PhraseDistanceModel


def confusion_metrics(confusion):
    recalls=[None if int(row.sum())==0 else float(row[i]/row.sum()) for i,row in enumerate(confusion)]
    precisions=[0. if int(confusion[:,i].sum())==0 else float(confusion[i,i]/confusion[:,i].sum()) for i in range(4)]
    f1=[0. if recall is None or recall+precision==0 else 2*recall*precision/(recall+precision) for recall,precision in zip(recalls,precisions)]
    return dict(recall_by_class=recalls,precision_by_class=precisions,f1_by_class=f1,
                macro_recall=statistics.mean(r for r in recalls if r is not None))


def distance_diagnostics(model,x,y):
    predicted=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),256):
            _,heads=model(x[i:i+256],return_labels=True);predicted.extend(heads[0].argmax(-1).tolist())
    pred=torch.tensor(predicted);valid=y>=0;confusion=torch.zeros((4,4),dtype=torch.long)
    for actual,guess in zip(y[valid].tolist(),pred[valid].tolist()):confusion[actual,guess]+=1
    metrics=confusion_metrics(confusion)
    return dict(scope='Only known paired-span targets; not unknown regions or general boundary detection',
                examples=int(valid.sum()),confusion_actual_rows_predicted_columns=confusion.tolist(),
                **metrics,
                majority_baseline=float(confusion.sum(1).max()/confusion.sum()))


def merge(root,folder,output):
    reports=[json.loads((root/f'seed-{seed}'/'evaluation.json').read_text()) for seed in (42,43,44)]
    for r in reports[1:]:
        for key in ('data_hash','initial_sha256','distance_train_class_counts','distance_class_weights'):
            if r[key]!=reports[0][key]:raise ValueError('Incompatible shards')
    experiments=[e for r in reports for e in r['experiments']]
    if sorted((e['seed'],e['annotation_weight']) for e in experiments)!=[(seed,w) for seed in (42,43,44) for w in (0.,.2)]:raise ValueError('Missing or duplicate run')
    _,rows,data_hash=load_data(folder)
    if data_hash!=reports[0]['data_hash']:raise ValueError('Changed dataset')
    x,*_=dataset(rows['test'],64);y=torch.tensor([r['phrase_distance'] for r in rows['test']]);torch.set_num_threads(1)
    for e in experiments:
        checkpoint=torch.load(root/f"seed-{e['seed']}"/f"{e['seed']}-{e['annotation_weight']}.pt",weights_only=True)
        model=PhraseDistanceModel();model.load_state_dict(checkpoint['model'])
        e['distance_diagnostics']=distance_diagnostics(model,x,y)
    summary={str(w):dict(pitch_accuracy=statistics.mean(e['test']['pitch_accuracy'] for e in experiments if e['annotation_weight']==w),
                        movement_macro=statistics.mean(e['test']['movement_macro'] for e in experiments if e['annotation_weight']==w),
                        distance_macro_recall=statistics.mean(e['distance_diagnostics']['macro_recall'] for e in experiments if e['annotation_weight']==w)) for w in (0.,.2)}
    result=dict(reports[0],seeds=[42,43,44],experiments=experiments,summary=summary,
                merge_note='All3predeclared independent seed shards; no best-seed selection. Added known-span class diagnostics after training, not for checkpoint selection.')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('data',type=Path);p.add_argument('output',type=Path);a=p.parse_args();merge(a.runs,a.data,a.output)
