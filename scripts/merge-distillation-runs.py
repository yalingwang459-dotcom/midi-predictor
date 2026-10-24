#!/usr/bin/env python3
"""Report all predeclared distillation arms, including rejected last states."""
import argparse,hashlib,importlib.util,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
spec=importlib.util.spec_from_file_location('distill_train',Path(__file__).with_name('train-note-distillation.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);helper=m.helper


def merge(root,folder,cache,previous,output):
    shards=[json.loads((root/f'seed-{s}'/'evaluation.json').read_text()) for s in (42,43,44)]
    _,rows,data_hash=load_data(folder);data=dataset(rows['test'],64);torch.set_num_threads(1)
    old=json.loads(previous.read_text());old_by_seed={e['seed']:e for e in old['experiments'] if e['exposure_probability']==.25}
    proof=json.loads((cache/'report.json').read_text());cache_sha=hashlib.sha256((cache/'train.npz').read_bytes()).hexdigest()
    if any(r['data_hash']!=data_hash or r['teacher_cache_sha256']!=cache_sha for r in shards):raise ValueError('Cache or data mismatch')
    if cache_sha!=proof['train_cache_sha256']:raise ValueError('Cache proof mismatch')
    experiments=[e for r in shards for e in r['experiments']]
    if sorted((e['seed'],e['teacher_kl_coefficient']) for e in experiments)!=[(s,k) for s in (42,43,44) for k in (0.,.5)]:raise ValueError('Missing matched run')
    for e in experiments:
        if e['before']!=old_by_seed[e['seed']]['after']:raise ValueError('Warm start not reproduced')
        state=torch.load(root/f"seed-{e['seed']}"/f"{e['seed']}-{e['teacher_kl_coefficient']}-last.pt",weights_only=True)
        model=ExposureNoteModel();model.load_state_dict(state['model'])
        e['unselected_last_test']=helper.evaluate(model,data,rows['test']);e['unselected_last_feedback']=helper.feedback(model,rows['test'])
    summary={}
    for k in (0.,.5):
        es=[e for e in experiments if e['teacher_kl_coefficient']==k]
        summary[str(k)]=dict(mean_selected_macro_style_accuracy=statistics.mean(e['after']['macro_style_pitch_accuracy'] for e in es),
                             by_style={s:statistics.mean(e['after']['by_style'][s]['pitch_accuracy'] for e in es) for s in helper.STYLES},
                             mean_unselected_last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in es),
                             mean_generated_same_pitch_rate=statistics.mean(z['stats']['same_pitch_rate'] for e in es for z in e['after_feedback']))
    report=dict(shards[0],teacher_preflight=proof,seeds=[42,43,44],experiments=experiments,summary=summary,
                reporting_note='All6predeclared matched runs; last-state metrics added after training for diagnostics only; validation alone selects weights, never test or best seed')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('data',type=Path);p.add_argument('cache',type=Path);p.add_argument('previous',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();merge(a.runs,a.data,a.cache,a.previous,a.output)
