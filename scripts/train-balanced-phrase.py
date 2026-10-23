#!/usr/bin/env python3
"""NC-SA personal experiment: naturally distributed next notes, balanced auxiliary batches. Never installs weights in the app."""
import argparse,hashlib,importlib.util,json,sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import dataset
from training.phrase_distance_model import PhraseDistanceModel
from training.balanced_phrase_sampling import class_pools,balanced_indices
spec=importlib.util.spec_from_file_location('temporal_train',Path(__file__).with_name('train-temporal-note.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def evaluate(model,data,labels):
    x,y,last,prior,ids=data;pred=[];dur=[];loss=0;aux_correct=[0]*labels.shape[1];aux_count=[0]*labels.shape[1];model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),256):
            outputs,aux=model(x[i:i+256],return_labels=True);target=y[i:i+256]
            pred.extend(outputs[0].argmax(-1).tolist());dur.extend(outputs[2].argmax(-1).tolist())
            loss+=float(F.cross_entropy(outputs[0],target[:,0],reduction='sum'))
            for j,z in enumerate(aux):
                valid=labels[i:i+256,j]!=-100
                aux_correct[j]+=int((z.argmax(-1)[valid]==labels[i:i+256,j][valid]).sum());aux_count[j]+=int(valid.sum())
    pred=torch.tensor(pred);matches=pred==y[:,0];work={}
    for name in sorted(set(ids)):
        mask=torch.tensor([i==name for i in ids]);work[name]=dict(examples=int(mask.sum()),pitch_accuracy=float(matches[mask].float().mean()))
    return dict(pitch_nll=loss/len(x),pitch_accuracy=float(matches.float().mean()),repeat_baseline=float((y[:,0]==127).float().mean()),
                duration_accuracy=float((torch.tensor(dur)==y[:,2]).float().mean()),by_movement=work,
                movement_macro=statistics.mean(v['pitch_accuracy'] for v in work.values()),
                annotation_accuracy=[None if n==0 else c/n for c,n in zip(aux_correct,aux_count)],annotation_examples=aux_count)


def train(folder,out,initial,seeds=(42,43,44),threads=1):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(threads)
    manifest,rows,data_hash=load_data(folder)
    if manifest['license']!='CC-BY-NC-SA-4.0':raise ValueError('Unexpected research license')
    data={s:dataset(r,64) for s,r in rows.items()};labels={s:torch.tensor([[r['phrase_distance']] for r in rr]) for s,rr in rows.items()}
    counts=torch.bincount(labels['train'][:,0][labels['train'][:,0]>=0],minlength=4).float()
    class_weights=torch.ones(4);pools=class_pools(labels['train'][:,0])
    initial_state=torch.load(initial,weights_only=True,map_location='cpu')['model'];experiments=[]
    for seed in seeds:
        for weight in (0.,.2):
            torch.manual_seed(seed);model=PhraseDistanceModel()
            missing,unexpected=model.load_state_dict(initial_state,strict=False)
            if unexpected or any(not k.startswith(('annotation_heads.','meter.','phase.','timing_projection.')) for k in missing):raise ValueError('Unexpected initial schema')
            main_generator=torch.Generator().manual_seed(seed+3000)
            auxiliary_generator=torch.Generator().manual_seed(seed+9000)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
            path=out/f'{seed}-{weight}.pt';best=float('inf');logs=[];started=time.perf_counter()
            for epoch in range(4):
                model.train();x,y,*_=data['train'];order=torch.randperm(len(x),generator=main_generator)
                for i in range(0,len(x),128):
                    idx=order[i:i+128];outputs=model(x[idx])
                    auxiliary_idx=balanced_indices(pools,16,auxiliary_generator)
                    _,aux=model(x[auxiliary_idx],return_labels=True)
                    loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(outputs))
                    if weight:
                        terms=[F.cross_entropy(z,labels['train'][auxiliary_idx,j]) for j,z in enumerate(aux) if (labels['train'][auxiliary_idx,j]!=-100).any()]
                        if terms:loss+=weight*sum(terms)/len(terms)
                    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                val=evaluate(model,data['validation'],labels['validation'])['pitch_nll'];logs.append(dict(epoch=epoch+1,validation_pitch_nll=val))
                print(json.dumps(dict(seed=seed,annotation_weight=weight,epoch=epoch+1,validation_pitch_nll=val)),flush=True)
                if val<best:
                    best=val;torch.save(dict(model=model.state_dict(),epoch=epoch+1,seed=seed,weight=weight,data_hash=data_hash,license='NC-SA source; personal noncommercial research only, not commercially cleared'),path)
            checkpoint=torch.load(path,weights_only=True);model.load_state_dict(checkpoint['model'])
            result=dict(seed=seed,annotation_weight=weight,selected_epoch=checkpoint['epoch'],parameters=sum(p.numel() for p in model.parameters()),
                        test=evaluate(model,data['test'],labels['test']),rollouts=helper.rollout(model,64),logs=logs,seconds=time.perf_counter()-started)
            # Deterministic one past-only prompt per held-out movement; no actual future score input.
            result['source_rollouts']=helper.source_rollouts(model,64,rows['test'])
            experiments.append(result);print(json.dumps({k:v for k,v in result.items() if k not in ('logs','rollouts','source_rollouts')}),flush=True)
    summary={str(w):dict(pitch_accuracy=statistics.mean(e['test']['pitch_accuracy'] for e in experiments if e['annotation_weight']==w),
                        movement_macro=statistics.mean(e['test']['movement_macro'] for e in experiments if e['annotation_weight']==w)) for w in (0.,.2)}
    report=dict(dataset=manifest,data_hash=data_hash,initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
                protocol='Fixed3seeds42/43/44,matched coefficient0/0.2,4epochs,natural next-note batch128 plus separate balanced auxiliary64,lr0.0003; validation pitch NLL selects checkpoints',
                output='Exactly one next-note event; auxiliary4class distance to explicitly paired phrase closing marker',
                limitations=['Staff1 voice1 monophonic runs are melody candidates, not verified lead','Outside paired intervals is unknown, not a negative',
                             'Annotation-derived distance accuracy does not certify musical phrase completion','No listening or minimum-Mac certification',
                             'NC-SA personal noncommercial experiment; not a commercially cleared model'],
                auxiliary_sampling='Replacement,16rows per known training class per step; unknowns excluded; independent RNG; both variants execute auxiliary forward for matched dropout consumption',
                distance_train_class_counts=counts.tolist(),distance_class_weights=class_weights.tolist(),
                seeds=list(seeds),threads=threads,experiments=experiments,summary=summary,installed_in_desktop=False,music_quality_verified=False)
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',required=True)
    p.add_argument('--seeds',nargs='+',type=int,choices=(42,43,44),default=[42,43,44]);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();train(a.data,a.out,a.init,a.seeds,a.threads)
