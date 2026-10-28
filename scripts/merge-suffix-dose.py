#!/usr/bin/env python3
"""Summarize all suffix-context seeds without post-test model promotion."""
import json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.trajectory_diagnostics import repetition_runs

def main():
 runs=[json.loads(Path(f'training/runs/suffix-dose-personal-v38/seed-{seed}/evaluation.json').read_text()) for seed in (42,43,44)]
 if len({r['data_hash'] for r in runs})!=1:raise ValueError('Data mismatch')
 experiments=[e for r in runs for e in r['experiments']];summary={}
 for e in experiments:
  for version in ('selected','last'):
   for p in e[version]['raw']:
    events=p['result']['generated_events'];labels=[[127 if i==0 else n[2]-events[i-1][2]+127,0 if i==0 else n[0]-events[i-1][0]-events[i-1][3],n[3],0] for i,n in enumerate(events)]
    p['result']['structural_runs']=repetition_runs(labels)
 for arm in ('full','short25','short50','short75'):
  group=[e for e in experiments if e['arm']==arm]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Missing seeds')
  item={'selected_epochs':[e['selected_epoch'] for e in group]}
  for version in ('selected','last'):
   item[version]=dict(macro_test_pitch_match=statistics.mean(e[version]['test']['macro_style_pitch_accuracy'] for e in group),native1_validation_source_match=statistics.mean(e[version]['validation_short']['native_context1']['source_match'] for e in group),native1_validation_repeat_prediction=statistics.mean(e[version]['validation_short']['native_context1']['repeat_prediction'] for e in group),native1_validation_nll=statistics.mean(e[version]['validation_short']['native_context1']['pitch_nll'] for e in group),native1_validation_source_repeat=statistics.mean(e[version]['validation_short']['native_context1']['source_repeat'] for e in group),worst_touching_same_pitch=max(p['result']['structural_runs']['same_pitch'] for e in group for p in e[version]['raw']),worst_touching_alternation=max(p['result']['structural_runs']['alternating_pitch'] for e in group for p in e[version]['raw']))
  summary[arm]=item
 report=dict(data_hash=runs[0]['data_hash'],protocol=runs[0]['protocol'],initial_sha256={str(r['seed']):r['initial_sha256'] for r in runs},summary=summary,experiments=experiments,scope='Matched legitimate-source suffix-dose supervision,not output penalties. Native short-context validation metrics and repeatedly inspected fixed test rollouts are diagnostics,not independent musicality/generalization certification. Selected and final retained,all seeds reported.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/suffix-dose-personal-v38-evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
