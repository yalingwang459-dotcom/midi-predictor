#!/usr/bin/env python3
"""Frozen validation preflight and conditional train-only teacher targets; no test teacher fitting."""
import argparse,collections,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch,numpy as np
from training.train import load_data
from training.teacher_next_pitch import context_events,predict_pitch
from training.temporal_note_model import dataset
from training.exposure_note_model import ExposureNoteModel
from training.multitrack_backend import MultitrackEngine


def select(rows,per_style):
    chosen=[];rejected=0
    for style in ('classical','pop_song','traditional_tune'):
        groups={}
        for i,r in enumerate(rows):
            if r['style']!=style:continue
            try:context_events(r)
            except ValueError:rejected+=1;continue
            groups.setdefault(r['composition_id'],[]).append(i)
        for g,indices in groups.items():indices.sort(key=lambda i:hashlib.sha256((rows[i]['song_id']+':'+str(rows[i]['source_target_start'])).encode()).hexdigest())
        n=0
        while n<per_style:
            made=False
            for group in sorted(groups):
                if not groups[group]:continue
                chosen.append(groups[group].pop());n+=1;made=True
                if n==per_style:break
            if not made:raise ValueError('Too few eligible distinct rows')
    return chosen,rejected


def cache(engine,rows,indices,path):
    groups=collections.defaultdict(list)
    for i in indices:groups[rows[i]['context_notes']].append(i)
    outputs={};times=[]
    for length,items in sorted(groups.items()):
        for p in range(0,len(items),4):
            selected=items[p:p+4];scores,ms=predict_pitch(engine,[rows[i] for i in selected]);times.extend([ms]*len(selected))
            for i,z in zip(selected,scores.numpy()):outputs[i]=z
        print(json.dumps(dict(context_notes=length,done=len(outputs),total=len(indices))),flush=True)
    np.savez_compressed(path,indices=np.array(indices,dtype=np.int64),pitch_logits=np.stack([outputs[i] for i in indices]))
    return outputs,times


def preflight(folder,out,config,weights,student):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    manifest,rows,data_hash=load_data(folder)
    vi,rejected=select(rows['validation'],64);ti,train_rejected=select(rows['train'],384)
    roster=dict(data_hash=data_hash,validation_indices=vi,train_indices=ti,protocol='Frozen before teacher inference;64validation and384train targets per style,round-robin composition groups; no test rows',
                eligibility='Observed context only; teacher16tick representation must preserve monophonic input',validation_ineligible_contexts=rejected,train_ineligible_contexts=train_rejected)
    (out/'roster.json').write_text(json.dumps(roster,indent=2)+'\n')
    engine=MultitrackEngine(config,weights,device='cpu')
    logits,times=cache(engine,rows['validation'],vi,out/'validation.npz')
    model=ExposureNoteModel();model.load_state_dict(torch.load(student,weights_only=True,map_location='cpu')['model']);model.eval()
    selected=[rows['validation'][i] for i in vi];x,y,last,_,_=dataset(selected,64)
    with torch.inference_mode():student_pitch=last+model(x)[0].argmax(-1)-127
    actual=last+y[:,0]-127;teacher_pitch=torch.tensor([int(logits[i].argmax()) for i in vi]);metrics={}
    for style in ('classical','pop_song','traditional_tune'):
        mask=torch.tensor([r['style']==style for r in selected]);metrics[style]=dict(examples=int(mask.sum()),teacher_accuracy=float((teacher_pitch[mask]==actual[mask]).float().mean()),student_accuracy=float((student_pitch[mask]==actual[mask]).float().mean()))
    teacher_mean=sum(r['teacher_accuracy'] for r in metrics.values())/3;student_mean=sum(r['student_accuracy'] for r in metrics.values())/3
    passed=teacher_mean>student_mean and all(r['teacher_accuracy']>=r['student_accuracy'] for r in metrics.values())
    report=dict(data_hash=data_hash,teacher=engine.info,student_sha256=hashlib.sha256(student.read_bytes()).hexdigest(),validation=metrics,
                teacher_macro=teacher_mean,student_macro=student_mean,distillation_preflight_passed=passed,
                gate='Teacher higher validation macro accuracy and no style below the student on paired64/style pilot; no claim of music-quality superiority',
                mean_offline_amortized_ms=float(np.mean(times)),timing_scope='CPUteacher grouped batches,offline only; not per-request or Mac latency',
                caveats=['Teacher pretraining source overlap with evaluation music unknown','Teacher chooses its own next onset before pitch; actual next onset never given',
                         'Small paired validation preflight,not untouched test or listening certification'],installed_in_desktop=False)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(validation_preflight=metrics,passed=passed)),flush=True)
    if passed:
        _,tt=cache(engine,rows['train'],ti,out/'train.npz');report['cached_train_targets']=len(ti)
        report['train_cache_sha256']=hashlib.sha256((out/'train.npz').read_bytes()).hexdigest()
    report['validation_cache_sha256']=hashlib.sha256((out/'validation.npz').read_bytes()).hexdigest()
    report['teacher_prediction_protocol']='Observed notes, known meter, fixed120BPM/piano; own greedy next onset constrained by past end+max2quarter rest; no repetition/harmony policy, no actual future note/timing inputs'
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--config',required=True,type=Path);p.add_argument('--weights',required=True,type=Path);p.add_argument('--student',required=True,type=Path)
    a=p.parse_args();preflight(a.data,a.out,a.config,a.weights,a.student)
