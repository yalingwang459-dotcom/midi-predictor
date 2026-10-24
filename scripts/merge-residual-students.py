#!/usr/bin/env python3
"""Capacity ablation report plus bounded Linux model-only latency, not Mac certification."""
import argparse,hashlib,importlib.util,json,platform,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset,features
from training.residual_note_student import ResidualNoteStudent
from training.exposure_note_model import ExposureNoteModel
spec=importlib.util.spec_from_file_location('residual_train',Path(__file__).with_name('train-residual-student.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);helper=m.helper


def benchmark(model):
    model.eval();notes=[(i*6,0,60+i%7,6,80) for i in range(64)]
    x=torch.tensor([features(notes,[[14,i*6%96] for i in range(64)],64)])
    times=[]
    with torch.inference_mode():
        for _ in range(20):model(x)
        for _ in range(100):
            start=time.perf_counter();model(x);times.append((time.perf_counter()-start)*1000)
    times.sort()
    return dict(median_ms=statistics.median(times),p95_ms=times[94],samples=100,context_notes=64,
                parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                scope='Warm Linux CPU1thread model-only call,synthetic64note context; no HTTP/audio/GUI/cold start and no Mac measurement')


def merge(root,folder,parents,previous,output):
    shards=[json.loads((root/f'seed-{s}'/'evaluation.json').read_text()) for s in (42,43,44)]
    _,rows,data_hash=load_data(folder);data=dataset(rows['test'],64);torch.set_num_threads(1)
    old=json.loads(previous.read_text());old_by_seed={e['seed']:e for e in old['experiments'] if e['teacher_kl_coefficient']==.5}
    experiments=[e for r in shards for e in r['experiments']]
    if any(r['data_hash']!=data_hash for r in shards) or sorted((e['seed'],e['hidden']) for e in experiments)!=[(s,w) for s in (42,43,44) for w in (128,256)]:raise ValueError('Incomplete/mismatched runs')
    for e in experiments:
        initial=parents/f"seed-{e['seed']}"/f"{e['seed']}-0.5.pt"
        base_state=torch.load(initial,weights_only=True)['model']
        if e['before']!=old_by_seed[e['seed']]['after']:raise ValueError('Function-preserving baseline not reproduced')
        model=ResidualNoteStudent(base_state,e['hidden'])
        state=torch.load(root/f"seed-{e['seed']}"/f"{e['seed']}-{e['hidden']}-last.pt",weights_only=True)
        model.load_state_dict(state['model']);e['unselected_last_test']=helper.evaluate(model,data,rows['test']);e['unselected_last_feedback']=helper.feedback(model,rows['test'])
    summary={}
    for w in (128,256):
        es=[e for e in experiments if e['hidden']==w]
        summary[str(w)]=dict(parameters=es[0]['parameters'],trainable_parameters=es[0]['trainable_parameters'],
                            pitch_accuracy=statistics.mean(e['after']['macro_style_pitch_accuracy'] for e in es),
                            by_style={s:statistics.mean(e['after']['by_style'][s]['pitch_accuracy'] for e in es) for s in helper.STYLES},
                            unselected_last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in es),
                            generated_same_pitch_rate=statistics.mean(z['stats']['same_pitch_rate'] for e in es for z in e['after_feedback']))
    initial=parents/'seed-42'/'42-0.5.pt';state=torch.load(initial,weights_only=True)['model'];base=ExposureNoteModel();base.load_state_dict(state)
    timing={'parent':benchmark(base)}
    for w in (128,256):
        model=ResidualNoteStudent(state,w);model.load_state_dict(torch.load(root/'seed-42'/f'42-{w}.pt',weights_only=True)['model']);timing[str(w)]=benchmark(model)
    report=dict(shards[0],seeds=[42,43,44],experiments=experiments,summary=summary,model_only_timing=timing,
                environment=dict(system=platform.system(),machine=platform.machine(),torch=torch.__version__),
                reporting_note='All6predeclared capacity runs; posthoc last-state diagnostics and fixed-seed42timing never select models. CPUcomponent measurements do not certify minimumMac/P95<500ms.')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(summary=summary,timing=timing),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('data',type=Path);p.add_argument('parents',type=Path);p.add_argument('previous',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();merge(a.runs,a.data,a.parents,a.previous,a.output)
