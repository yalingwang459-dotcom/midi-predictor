"""Exact past-input label conflicts and feasibility; no model or lookup predictor."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-balanced-exits-v333.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

def main():
    records,vocab,tensors,_=p.t.setup()
    protocol=dict(date='2026-11-26',purpose='Exact L16 input identifiability on TRAIN only. Actual float32 past tensors and lengths, including first-wait normalization. Labels/cohorts used only in this diagnostic, never predictor inputs or a deployable lookup.',
        dataset_sha256=p.t.role.sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'),implementation_sha256=p.t.role.sha(Path(__file__)),
        calculations='Top1 memorization ceiling is sum of largest target multiplicity per exact-input group. Also construct a diagnostic choice: preserve all observed same-pitch TRAIN targets if present in a group; otherwise choose most frequent repeat-exit target, falling back to most frequent target. This tests label compatibility, NOT learned capacity/generalization or an inference method.',optimizer_updates=0,installed=False)
    p.t.role.freeze(p.R/'input-identifiability-v335-protocol.json',protocol)
    groups=collections.defaultdict(list)
    selected=[i for i,r in enumerate(records) if r['metadata']['split']=='train' and r['metadata']['requested_length']==16]
    for i in selected:
        length=int(tensors['lengths'][i]);key=(length,tensors['pitch'][i,:length].numpy().tobytes(),tensors['interval'][i,:length].numpy().tobytes(),tensors['numeric'][i,:length].numpy().tobytes())
        groups[key].append(i)
    ceiling=0;conflicts=[];scores={d:{kind:dict(n=0,correct=0) for kind in ('background','repeat_continue','repeat_exit')} for d in ('old','new')};all_same=kept_same=0
    for key,ids in groups.items():
        counts=collections.Counter(int(tensors['y'][i,0]) for i in ids);ceiling+=max(counts.values())
        last=int(tensors['pitch'][ids[0],key[0]-1]);exit_counts=collections.Counter(int(tensors['y'][i,0]) for i in ids if records[i]['metadata']['source_fullhistory_kind']=='repeat_exit')
        choice=last if last in counts else min(exit_counts or counts,key=lambda y:(-(exit_counts or counts)[y],y))
        if len(counts)>1:
            conflicts.append(dict(input_sha256=hashlib.sha256(str(key[0]).encode()+b''.join(key[1:])).hexdigest(),ids=ids,target_counts=dict(counts),contains_repeat_target=last in counts,
                exit_targets=sum(records[i]['metadata']['source_fullhistory_kind']=='repeat_exit' for i in ids)))
        for i in ids:
            r=records[i];y=int(tensors['y'][i,0]);score=scores[r['metadata']['domain']][r['metadata']['source_fullhistory_kind']];score['n']+=1;score['correct']+=int(choice==y)
            if y==last:all_same+=1;kept_same+=int(choice==y)
    assert len(selected)==9315 and all_same==kept_same
    out=dict(complete=True,optimizer_updates=0,TRAIN_L16_positions=len(selected),exact_input_groups=len(groups),conflicting_groups=len(conflicts),deterministic_TRAIN_top1_ceiling=ceiling,
        diagnostic_repeat_preserving_choice_scores=scores,all_same_pitch_targets_preserved=dict(n=all_same,correct=kept_same),conflicts=conflicts,
        scope='Ceiling/label compatibility only. No lookup model exported or used for training/inference. Not proof current encoder can fit or generalize.',installed=False)
    p.t.role.write(p.R/'input-identifiability-v335-audit.json',out)
    print({k:v for k,v in out.items() if k!='conflicts'},flush=True)

if __name__=='__main__':main()
