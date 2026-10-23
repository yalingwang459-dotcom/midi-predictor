#!/usr/bin/env python3
"""Fixed ablation:16 notes,64 notes,64 notes+observed beat; one-note outputs."""
import argparse,importlib.util,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import TemporalNoteModel,dataset,features
from training.interval_note_model import unpack
from training.melody_policy import horizontal_stats
spec=importlib.util.spec_from_file_location('harmony_train',Path(__file__).with_name('train-harmony-note.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def rollout(model,limit):
    results=[];model.eval()
    for name,pitches in [('chromatic-down',[72,71,70]),('motif',[60,64,67,64,60,64,67]),('same',[79,79])]:
        notes=[(i*12,0,p,12,80) for i,p in enumerate(pitches)]
        with torch.inference_mode():
            for _ in range(24):
                timing=[[14,n[0]%96] for n in notes]
                out=model(torch.tensor([features(notes,timing,limit)]))
                pitch=notes[-1][2]+int(out[0].argmax())-127
                gap=int(out[1][0,:49].argmax());duration=1+int(out[2][0,1:97].argmax())
                notes.append((notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,int(out[3].argmax())*8+4))
        results.append(dict(prompt=name,events=notes,stats=horizontal_stats([n[2] for n in notes])))
    return results


def source_rollouts(model,limit,rows):
    results=[];model.eval()
    for work in sorted(set(r['song_id'] for r in rows)):
        candidates=[r for r in rows if r['song_id']==work]
        row=next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes']))
        notes,_=unpack(row);timing=[list(t) for t in row['observed_timing']]
        seed_count=len(notes)
        with torch.inference_mode():
            for _ in range(24):
                out=model(torch.tensor([features(notes,timing,limit)]))
                pitch=notes[-1][2]+int(out[0].argmax())-127
                gap=int(out[1][0,:49].argmax());duration=1+int(out[2][0,1:97].argmax())
                meter_id,phase=timing[-1];numerator=(meter_id-1)//4+1;denominator=(2,4,8,16)[(meter_id-1)%4]
                new_phase=(phase+notes[-1][3]+gap)%(numerator*96//denominator)
                timing.append([meter_id,new_phase])
                notes.append((notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,int(out[3].argmax())*8+4))
        results.append(dict(work=work,prompt_notes=seed_count,generated_pitches=[n[2] for n in notes[seed_count:]],
                            stats=horizontal_stats([n[2] for n in notes[seed_count:]])))
    return results


def train(folder,out,initial):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    manifest,rows,data_hash=load_data(folder)
    state=torch.load(initial,weights_only=True,map_location='cpu')['model'];experiments=[]
    for seed in (42,43,44):
        for limit,beat in ((16,False),(64,False),(64,True)):
            data={s:dataset(r,limit) for s,r in rows.items()}
            torch.manual_seed(seed);model=TemporalNoteModel(beat)
            missing,unexpected=model.load_state_dict(state,strict=False)
            if unexpected or set(missing)!={'meter.weight','phase.weight','timing_projection.weight'}:raise ValueError('Invalid initialization')
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
            best=float('inf');logs=[];started=time.perf_counter();path=out/f'{seed}-{limit}-{beat}.pt'
            for epoch in range(12):
                model.train();x,y,*_=data['train'];order=torch.randperm(len(x))
                for i in range(0,len(x),64):
                    idx=order[i:i+64];outputs=model(x[idx]);loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(outputs))
                    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                validation=helper.metrics(model,data['validation'])['pitch_nll'];logs.append(dict(epoch=epoch+1,validation_pitch_nll=validation))
                if validation<best:
                    best=validation;torch.save(dict(model=model.state_dict(),epoch=epoch+1,seed=seed,limit=limit,use_beat=beat,data_hash=data_hash),path)
            checkpoint=torch.load(path,weights_only=True);model.load_state_dict(checkpoint['model'])
            item=dict(seed=seed,context_limit=limit,use_beat=beat,selected_epoch=checkpoint['epoch'],
                      parameters=sum(p.numel() for p in model.parameters()),test=helper.metrics(model,data['test']),
                      rollouts=rollout(model,limit),source_rollouts=source_rollouts(model,limit,rows["test"]),logs=logs,seconds=time.perf_counter()-started)
            experiments.append(item);print(json.dumps({k:v for k,v in item.items() if k not in ('logs','rollouts')}),flush=True)
    report=dict(dataset=manifest,data_hash=data_hash,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
                protocol='Fixed3seeds x3ablations,12epochs,lr0.0003,batch64,validation pitch-NLL selection; same target rows across variants',
                architecture='Packed GRU ignores padding; pretrained note weights, zero-init additive observed-beat projection; no auxiliary harmony loss',
                causality='Only observed note onsets/meter/phase; no target timing, future key or phrase endpoint',
                limits=['64notes bounded by32quarter-note token horizon','No phrase labels or long-term composition objective',
                        'Exploratory reused works, not an untouched benchmark','No Mac or listening certification'],
                experiments=experiments,installed_in_desktop=False,music_quality_verified=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--init',required=True)
    a=p.parse_args();train(a.data,a.out,a.init)
