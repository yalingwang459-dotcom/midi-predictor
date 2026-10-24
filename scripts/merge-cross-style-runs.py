#!/usr/bin/env python3
"""Combine all fixed adaptation seeds; never choose a best test seed."""
import argparse,json,statistics
from pathlib import Path

def merge(root,output):
    runs=[json.loads((root/f'seed-{s}'/'evaluation.json').read_text()) for s in (42,43,44)]
    if [r['seed'] for r in runs]!=[42,43,44] or len({r['data_hash'] for r in runs})!=1:raise ValueError('Invalid seed roster/data hash')
    summary={}
    for phase in ('before','after'):
        summary[phase]=dict(macro_style_pitch_accuracy=statistics.mean(r[phase]['macro_style_pitch_accuracy'] for r in runs),
                            macro_style_composition_accuracy=statistics.mean(r[phase]['macro_style_composition_accuracy'] for r in runs),
                            by_style={style:{key:statistics.mean(r[phase]['by_style'][style][key] for r in runs) for key in ('pitch_accuracy','top3_accuracy','composition_macro','repeat_last_baseline','continue_interval_baseline')} for style in runs[0][phase]['by_style']},
                            by_domain={style:statistics.mean(r[phase]['by_domain'][style]['pitch_accuracy'] for r in runs) for style in runs[0][phase]['by_domain']})
    report=dict(dataset=runs[0]['dataset'],data_hash=runs[0]['data_hash'],summary=summary,experiments=runs,
                protocol='All3fixed seeds reported; same frozen test roster before/after; validation-only checkpoint selection; three repertoire scores equally weighted',
                limitations=runs[0]['dataset']['limitations']+['Small coarse-source pilot; no style-controlled generation or broad generalization guarantee','Single-step scores do not certify feedback music quality; existing classical holdouts reused'],
                trained=True,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('output',type=Path);a=p.parse_args();merge(a.runs,a.output)
