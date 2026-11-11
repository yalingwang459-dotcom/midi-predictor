#!/usr/bin/env python3
"""All frozen probes, no model/optimizer selection."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 file=ROOT/'training/reports/optimizer-conflict-v129-results.json';r=json.loads(file.read_text());out=[]
 for arm in r['results']:
  kinds={}
  for kind in ['common','supplement','full']:
   entries=[(w['gradient_comparison'][kind],next(p for p in w['probes'] if p['kind']==kind)) for w in arm['windows']];deltas=[p['rare_pitch_nll_delta'] for _,p in entries];kinds[kind]=dict(n=len(entries),raw_dot_negative=sum(g['dot_rare_pitch_gradient']<0 for g,_ in entries),rare_mean_nll_increases=sum(d>1e-6 for d in deltas),rare_mean_nll_decreases=sum(d< -1e-6 for d in deltas),mean_rare_nll_delta=sum(deltas)/len(deltas),negative_raw_dot_but_actual_nll_decreases=sum(g['dot_rare_pitch_gradient']<0 and p['rare_pitch_nll_delta']< -1e-6 for g,p in entries),positive_raw_dot_but_actual_nll_increases=sum(g['dot_rare_pitch_gradient']>0 and p['rare_pitch_nll_delta']>1e-6 for g,p in entries),after_exact_counts=sorted(set(p['after']['rare_exit']['pitch_correct'] for _,p in entries)),after_repeat_counts=sorted(set(p['after']['rare_exit']['predicted_repeat'] for _,p in entries)))
  out.append(dict(seed=arm['seed'],variant=arm['variant'],before_rare=arm['before']['rare_exit'],batch_probes=kinds,standalone=[dict(kind=p['kind'],rare_nll_delta=p['rare_pitch_nll_delta'],normal_reference_nll_delta=p['normal_pitch_nll_delta'],rare_after=p['after']['rare_exit'],legitimate_repeat_after=p['after']['legitimate_repeat']) for p in arm['standalone_probes']]))
 summary=dict(result_report_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),results=out,limits='Four real rare-exit positions, one work, final checkpoints and8independent next-batch updates only. Mean loss reduction is not per-example improvement or changed argmax. No whole-training causal diagnosis, independent test musicality, continued training or useful-model claim.',permanent_training_updates=0,installed=False)
 (ROOT/'training/reports/optimizer-conflict-v129-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for arm in out:print(arm['seed'],arm['variant'],arm['batch_probes']['full'])
if __name__=='__main__':main()
