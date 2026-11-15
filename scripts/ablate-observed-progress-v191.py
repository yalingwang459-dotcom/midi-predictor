#!/usr/bin/env python3
"""Fixed treatment weights: remove count cue on identical true-source queries."""
import gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial191',ROOT/'scripts/train-observed-progress-v191.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,lines,vocab,deltas,_,_=m.data();writer=m.helper().helper().helper();folder=ROOT/'training/research-archives/observed-progress-v191';results=[]
 with torch.no_grad():
  for seed in (17,29):
   model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);path=folder/f'observed_count-{seed}-2304.pt';original_sha=writer.sha(path);model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();rows=[];raw=[]
   for line in lines:
    ids=list(range(len(line['rows'])));model.progress_enabled=True;a=model.queries(line['seq'],ids,line['metadata']);model.progress_enabled=False;b=model.queries(line['seq'],ids,line['metadata']);model.progress_enabled=True
    changed=int((a[0].argmax(-1)!=b[0].argmax(-1)).sum());tv=float((a[0].softmax(-1)-b[0].softmax(-1)).abs().sum(-1).mean()/2);rows.append(dict(line=line['line'],queries=len(ids),pitch_argmax_changed=changed,pitch_probability_mean_total_variation=tv));raw.append(dict(line=line['line'],with_count_pitch_classes=a[0].argmax(-1).tolist(),without_count_pitch_classes=b[0].argmax(-1).tolist()))
   dest=folder/f'count-ablation-{seed}.json.gz';dest.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0));result=dict(seed=seed,source_queries=5265,pitch_argmax_changed=sum(x['pitch_argmax_changed'] for x in rows),lines=rows,raw_sha256=writer.sha(dest),checkpoint_unchanged=writer.sha(path)==original_sha);results.append(result);print(result,flush=True)
 writer.write(ROOT/'training/reports/observed-progress-v191-ablation.json',dict(results=results,optimizer_updates=0,scope='Fixed treatment parameters on identical real source histories, cue removal only. An off-distribution intervention can show functional use, not a musicity cause, a trained-control comparison, or a proposed deployed cue switch.'))
if __name__=='__main__':main()
