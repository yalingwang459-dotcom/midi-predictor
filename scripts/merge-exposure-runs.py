#!/usr/bin/env python3
"""Report all matched exposure arms; selected and unselected last weights remain distinct."""
import argparse,importlib.util,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
spec=importlib.util.spec_from_file_location('exposure_train',Path(__file__).with_name('train-exposure-note.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
helper=m.helper


def merge(root,folder,previous,output):
    shards=[json.loads((root/f'seed-{s}'/'evaluation.json').read_text()) for s in (42,43,44)]
    _,rows,data_hash=load_data(folder);data=dataset(rows['test'],64);torch.set_num_threads(1)
    old=json.loads(previous.read_text());old_by_seed={e['seed']:e for e in old['experiments']}
    experiments=[e for r in shards for e in r['experiments']]
    if len({r['data_hash'] for r in shards})!=1 or shards[0]['data_hash']!=data_hash:raise ValueError('Data mismatch')
    if sorted((e['seed'],e['exposure_probability']) for e in experiments)!=[(s,p) for s in (42,43,44) for p in (0.,.25)]:raise ValueError('Incomplete arms')
    for e in experiments:
        if e['before']!=old_by_seed[e['seed']]['after']:raise ValueError('Warm-start benchmark changed')
        path=root/f"seed-{e['seed']}"/f"{e['seed']}-{e['exposure_probability']}-last.pt"
        checkpoint=torch.load(path,weights_only=True);model=ExposureNoteModel();model.load_state_dict(checkpoint['model'])
        e['unselected_last_test']=helper.evaluate(model,data,rows['test'])
        e['unselected_last_feedback']=helper.feedback(model,rows['test'])
    summary={}
    for p in (0.,.25):
        es=[e for e in experiments if e['exposure_probability']==p]
        summary[str(p)]=dict(mean_selected_macro_style_accuracy=statistics.mean(e['after']['macro_style_pitch_accuracy'] for e in es),
                             by_style={s:statistics.mean(e['after']['by_style'][s]['pitch_accuracy'] for e in es) for s in helper.STYLES},
                             mean_unselected_last_macro_style_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in es),
                             mean_generated_same_pitch_rate=statistics.mean(z['stats']['same_pitch_rate'] for e in es for z in e['after_feedback']))
    report=dict(shards[0],experiments=experiments,summary=summary,seeds=[42,43,44],
                reporting_note='All6matched runs; selected weights governed by validation only. Last3epoch weights assessed posthoc separately, never promoted by test results.',
                benchmark_note='Frozen v12test checksum; every arm reproduces corresponding previous selected note predictions before training')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('data',type=Path);p.add_argument('previous',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();merge(a.runs,a.data,a.previous,a.output)
