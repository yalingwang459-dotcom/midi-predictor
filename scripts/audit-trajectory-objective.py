#!/usr/bin/env python3
"""TRAIN-only fresh rollout diagnostic, never a runtime preference rule."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.trajectory_contrast import build_pairs
from training.trajectory_diagnostics import repetition_runs

@torch.inference_mode()
def scores(model,states,labels):
    result=[]
    for i in range(0,len(states),4):
        s=states[i:i+4];t=labels[i:i+4].flatten(0,1);z=model(s.flatten(0,1))
        result.append(torch.stack([a.log_softmax(-1).gather(1,t[:,j:j+1]).reshape(len(s),24).sum(1) for j,a in enumerate(z)],1))
    return torch.cat(result)

def summarize(records):
    if not records:return dict(count=0)
    return dict(count=len(records),source_raw_joint_win_fraction=sum(r['raw_joint_margin']>0 for r in records)/len(records),source_relative_joint_win_fraction=sum(r['relative_joint_margin']>0 for r in records)/len(records),source_raw_pitch_win_fraction=sum(r['raw_pitch_margin']>0 for r in records)/len(records),mean_raw_joint_margin=sum(r['raw_joint_margin'] for r in records)/len(records),mean_relative_joint_margin=sum(r['relative_joint_margin'] for r in records)/len(records),maximum_touching_same_pitch=max(r['generated_structure']['same_pitch'] for r in records),maximum_touching_alternation=max(r['generated_structure']['alternating_pitch'] for r in records))

def main(seed):
    torch.set_num_threads(1)
    _,rows,h=load_data('training/data/source-integrity-personal-v29')
    root=Path(f'training/runs/trajectory-refresh-personal-v33/seed-{seed}')
    cache=torch.load(root/'pairs.pt',weights_only=True)
    if cache['data_hash']!=h:raise ValueError('Data mismatch')
    positions=[style*256+i for style in range(3) for i in range(32)]
    indices=[cache['indices'][i] for i in positions]
    x=dataset([rows['train'][i] for i in indices],64)[0]
    reference=FreshNoteModel();reference.load_state_dict(torch.load(f'training/runs/trajectory-contrast-personal-v32/seed-{seed}/contrast-last.pt',weights_only=True)['model'],strict=True);reference.eval()
    results=[]
    for arm in ('fixed','refreshed'):
        ckpt=root/(arm+'-last.pt');m=FreshNoteModel();m.load_state_dict(torch.load(ckpt,weights_only=True)['model'],strict=True);m.eval()
        parts=[build_pairs(m,x[i:i+24],24) for i in range(0,len(x),24)]
        fresh={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
        ps,ns,py,ny=[fresh[k] for k in ('positive_states','negative_states','positive_labels','negative_labels')]
        raw=scores(m,ps,py)-scores(m,ns,ny)
        relative=raw-(scores(reference,ps,py)-scores(reference,ns,ny))
        records=[]
        for j,index in enumerate(indices):
            source=repetition_runs(py[j].tolist());generated=repetition_runs(ny[j].tolist())
            records.append(dict(train_row=index,work=rows['train'][index]['song_id'],style=rows['train'][index]['style'],source_structure=source,generated_structure=generated,raw_joint_margin=float(raw[j].sum()),relative_joint_margin=float(relative[j].sum()),raw_pitch_margin=float(raw[j,0]),relative_pitch_margin=float(relative[j,0]),raw_margin_by_head=raw[j].tolist(),relative_margin_by_head=relative[j].tolist(),generated_labels=ny[j].tolist()))
        groups={'all':records,'generated_same_ge8':[r for r in records if r['generated_structure']['same_pitch']>=8],'generated_alternating_ge8':[r for r in records if r['generated_structure']['alternating_pitch']>=8],'source_same_ge8':[r for r in records if r['source_structure']['same_pitch']>=8]}
        result=dict(seed=seed,arm=arm,checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),summary={name:summarize(rs) for name,rs in groups.items()},records=records)
        results.append(result);print(json.dumps(dict(seed=seed,arm=arm,summary=result['summary'])),flush=True)
    report=dict(data_hash=h,train_indices=indices,scope='First32 source-selected TRAIN contexts per style; fresh24-event own-model greedy alternatives; >=8 structural strata are descriptive, not quality labels or runtime constraints. Source preference proxy and reference-relative improvement need not agree with absolute source preference or musicality. No test selection, training, or inference changes.',experiments=results)
    Path(f'training/reports/trajectory-objective-audit-v34-seed-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(42,43,44),required=True);main(p.parse_args().seed)
