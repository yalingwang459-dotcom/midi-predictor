#!/usr/bin/env python3
"""Personal cross-repertoire adaptation: frozen evaluation, no genre oracle or phrase labels."""
import argparse,hashlib,importlib.util,json,math,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.phrase_distance_model import PhraseDistanceModel
spec=importlib.util.spec_from_file_location('temporal_helper',Path(__file__).with_name('train-temporal-note.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
STYLES=('classical','pop_song','traditional_tune')


def style_pools(rows):
    if any(r['style'] not in STYLES for r in rows):raise ValueError('Unknown repertoire label')
    result={s:torch.tensor([i for i,r in enumerate(rows) if r['style']==s],dtype=torch.long) for s in STYLES}
    if any(len(v)==0 for v in result.values()):raise ValueError('Missing train repertoire')
    return result


def style_batch(pools,per_style,generator):
    idx=torch.cat([p[torch.randint(len(p),(per_style,),generator=generator)] for p in pools.values()])
    return idx[torch.randperm(len(idx),generator=generator)]


def evaluate(model,data,rows):
    x,y,last,prior,ids=data;pred=[];top3=[];dur=[];gap=[];losses=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),256):
            z=model(x[i:i+256]);target=y[i:i+256]
            pred.extend(z[0].argmax(-1).tolist());top3.extend((z[0].topk(3,-1).indices==target[:,0:1]).any(-1).tolist())
            dur.extend(z[2].argmax(-1).tolist());gap.extend(z[1].argmax(-1).tolist())
            losses.extend(F.cross_entropy(z[0],target[:,0],reduction='none').tolist())
    pred=torch.tensor(pred);matches=pred==y[:,0];top3=torch.tensor(top3);dur=torch.tensor(dur);gap=torch.tensor(gap);losses=torch.tensor(losses)
    linear=(last+last-prior).clamp(0,127)-last+127
    def subset(indices):
        idx=torch.tensor(indices);groups={}
        for i in indices:groups.setdefault(rows[i]['composition_id'],[]).append(i)
        per_group={g:float(matches[torch.tensor(ii)].float().mean()) for g,ii in groups.items()}
        return dict(examples=len(indices),compositions=len(groups),pitch_accuracy=float(matches[idx].float().mean()),top3_accuracy=float(top3[idx].float().mean()),
                    pitch_nll=float(losses[idx].mean()),duration_accuracy=float((dur[idx]==y[idx,2]).float().mean()),gap_accuracy=float((gap[idx]==y[idx,1]).float().mean()),
                    repeat_last_baseline=float((y[idx,0]==127).float().mean()),continue_interval_baseline=float((y[idx,0]==linear[idx]).float().mean()),
                    composition_macro=statistics.mean(per_group.values()),per_composition=per_group)
    styles={s:subset([i for i,r in enumerate(rows) if r['style']==s]) for s in STYLES}
    domains={s:subset([i for i,r in enumerate(rows) if r['domain']==s]) for s in sorted({r['domain'] for r in rows})}
    return dict(by_style=styles,by_domain=domains,macro_style_pitch_accuracy=statistics.mean(v['pitch_accuracy'] for v in styles.values()),
                macro_style_composition_accuracy=statistics.mean(v['composition_macro'] for v in styles.values()),
                macro_style_pitch_nll=statistics.mean(v['pitch_nll'] for v in styles.values()))


def feedback(model,rows):
    chosen=[]
    for domain in sorted({r['domain'] for r in rows}):
        names=sorted({r['song_id'] for r in rows if r['domain']==domain},key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:2]
        chosen.extend(r for r in rows if r['song_id'] in names)
    return helper.source_rollouts(model,64,chosen)


def train(folder,out,initial,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(seed)
    manifest,rows,data_hash=load_data(folder);data={s:dataset(r,64) for s,r in rows.items()}
    model=PhraseDistanceModel();model.load_state_dict(torch.load(initial,weights_only=True,map_location='cpu')['model'])
    # All source partitions/roster frozen before inference. No test value affects training/selection.
    before=evaluate(model,data['test'],rows['test']);before_feedback=feedback(model,rows['test'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);pools=style_pools(rows['train'])
    generator=torch.Generator().manual_seed(seed+12000);steps_per_epoch=math.ceil(len(rows['train'])/96);logs=[];best=float('inf');started=time.perf_counter()
    for epoch in range(3):
        model.train();x,y,*_=data['train']
        for _ in range(steps_per_epoch):
            idx=style_batch(pools,32,generator);z=model(x[idx]);loss=sum(F.cross_entropy(v,y[idx,j]) for j,v in enumerate(z))
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        validation=evaluate(model,data['validation'],rows['validation']);value=validation['macro_style_pitch_nll']
        logs.append(dict(epoch=epoch+1,validation_macro_style_nll=value));print(json.dumps(logs[-1]),flush=True)
        if value<best:
            best=value;torch.save(dict(model=model.state_dict(),epoch=epoch+1,seed=seed,data_hash=data_hash,
                                     use_scope='Personal noncommercial mixed-source research; not commercially cleared'),out/'best.pt')
    checkpoint=torch.load(out/'best.pt',weights_only=True);model.load_state_dict(checkpoint['model'])
    after=evaluate(model,data['test'],rows['test']);after_feedback=feedback(model,rows['test'])
    report=dict(dataset=manifest,data_hash=data_hash,seed=seed,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),selected_epoch=checkpoint['epoch'],
                parameters=sum(p.numel() for p in model.parameters()),protocol='Fixed3epochs,balanced repertoire batch32each=96,with replacement,lr0.0003; choose checkpoint by validation mean per-style pitch NLL; no test-driven adjustments',
                steps=steps_per_epoch*3,samples_per_style=steps_per_epoch*3*32,
                training_objective='Next-note event only; no invented phrase/cadence labels for pop/traditional; style tags used for sampling/evaluation, never model inputs',
                before=before,after=after,before_feedback=before_feedback,after_feedback=after_feedback,logs=logs,seconds=time.perf_counter()-started,
                installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(seed=seed,before=before['macro_style_pitch_accuracy'],after=after['macro_style_pitch_accuracy'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    a=p.parse_args();train(a.data,a.out,a.init,a.seed)
