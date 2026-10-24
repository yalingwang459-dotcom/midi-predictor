#!/usr/bin/env python3
"""Aggregate every predeclared seed/arm without test-based model selection."""
import argparse,json,statistics
from pathlib import Path


def merge(root,manifest,output):
    runs=[json.loads((root/f'seed-{s}'/'evaluation.json').read_text()) for s in (42,43,44)]
    experiments=[e for r in runs for e in r['experiments']]
    if sorted((e['seed'],e['arm']) for e in experiments)!=[(s,a) for s in (42,43,44) for a in ('control','exposure')]:raise ValueError('Incomplete runs')
    if len({r['expanded_data_hash'] for r in runs})!=1 or len({r['parent_data_hash'] for r in runs})!=1:raise ValueError('Dataset mismatch')
    for seed in (42,43,44):
        pair=[e for e in experiments if e['seed']==seed]
        if pair[0]['before']!=pair[1]['before'] or pair[0]['before_feedback']!=pair[1]['before_feedback']:raise ValueError('Unmatched baseline')
    previous=json.loads(Path('training/reports/retention-distill-personal-v17-evaluation.json').read_text())
    anchors={e['seed']:e['after'] for e in previous['experiments'] if e['arm']=='retention'}
    if any(e['before']!=anchors[e['seed']] for e in experiments):raise ValueError('Wrong v17baseline')
    summary={}
    for arm in ('control','exposure'):
        es=[e for e in experiments if e['arm']==arm]
        summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in es],
                          pitch_accuracy=statistics.mean(e['after']['macro_style_pitch_accuracy'] for e in es),
                          by_style={s:statistics.mean(e['after']['by_style'][s]['pitch_accuracy'] for e in es) for s in es[0]['after']['by_style']},
                          unselected_last_accuracy=statistics.mean(e['unselected_last']['macro_style_pitch_accuracy'] for e in es),
                          generated_same_pitch_rate=statistics.mean(z['stats']['same_pitch_rate'] for e in es for z in e['after_feedback']),
                          unselected_last_same_pitch_rate=statistics.mean(z['stats']['same_pitch_rate'] for e in es for z in e['unselected_last_feedback']))
        summary[arm]['exposure_counts_by_seed']={str(e['seed']):e['exposure_counts'] for e in es}
        for stage in ('before_repeat','after_repeat'):
            stats=[e[stage]['after_repeated_context'] for e in es]
            summary[arm][stage]=dict(examples_per_seed=stats[0]['examples'],true_repeat_per_seed=stats[0]['true_repeat'],true_change_per_seed=stats[0]['true_change'],
                                    false_repeat_rate=sum(v['false_repeat'] for v in stats)/sum(v['true_change'] for v in stats),
                                    repeat_recall=1-sum(v['missed_repeat'] for v in stats)/sum(v['true_repeat'] for v in stats),
                                    pitch_accuracy=statistics.mean(v['pitch_accuracy'] for v in stats),repeat_brier=statistics.mean(v['repeat_brier'] for v in stats))
    report=dict(protocol=runs[0]['protocol'],seed_provenance=[{k:r[k] for k in ('seed','initial_sha256','parent_logits_sha256','rehearsal_samples','total_updates_per_run','presentations_per_style_per_run')} for r in runs],parent_data_hash=runs[0]['parent_data_hash'],expanded_data_hash=runs[0]['expanded_data_hash'],
                source_manifest=json.loads(manifest.read_text()),seeds=[42,43,44],experiments=experiments,summary=summary,
                limitations=['Personal noncommercial only,not commercially cleared','Previously inspected frozen test,not fresh statistical confirmation',
                             'Three-step generated pitches retain source rhythm; original target after divergent history is a recovery surrogate,not the unique musical answer','No Mac latency or listening certification'],
                installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);a=p.parse_args();merge(a.runs,a.manifest,a.output)
