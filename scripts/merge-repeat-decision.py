#!/usr/bin/env python3
"""Aggregate all predefined calibration arms without selecting by test."""
import json,statistics
from pathlib import Path

runs=[json.loads(Path(f'training/runs/repeat-decision-personal-v22/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
if len({r['data_hash'] for r in runs})!=1 or any(r['repeat_pool_proof']!=runs[0]['repeat_pool_proof'] for r in runs):raise ValueError('Mismatched training data')
es=[e for r in runs for e in r['experiments']]
if sorted((e['seed'],e['arm']) for e in es)!=[(s,a) for s in (42,43,44) for a in ('explicit_state','hidden_only')]:raise ValueError('Incomplete runs')
old=json.loads(Path('training/reports/generated-teacher-personal-v20-evaluation.json').read_text());anchors={e['seed']:e['after'] for e in old['experiments'] if e['arm']=='teacher'}
if any(e['before']!=anchors[e['seed']] for e in es):raise ValueError('Wrong baseline')
summary={}
for arm in ('hidden_only','explicit_state'):
 group=[e for e in es if e['arm']==arm]
 summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['after']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['after']['by_style'][s]['pitch_accuracy'] for e in group) for s in group[0]['after']['by_style']},same_pitch_rate=statistics.mean(v['stats']['same_pitch_rate'] for e in group for v in e['after_feedback']),unselected_last_accuracy=statistics.mean(e['unselected_last']['macro_style_pitch_accuracy'] for e in group),unselected_last_same_pitch_rate=statistics.mean(v['stats']['same_pitch_rate'] for e in group for v in e['unselected_last_feedback']))
 sub=[e['after_repeat']['after_repeated_context'] for e in group]
 summary[arm]['repeat_diagnostics']=dict(false_repeat_rate=sum(z['false_repeat'] for z in sub)/sum(z['true_change'] for z in sub),genuine_repeat_recall=1-sum(z['missed_repeat'] for z in sub)/sum(z['true_repeat'] for z in sub),brier=statistics.mean(z['repeat_brier'] for z in sub))
report=dict(protocol=runs[0]['protocol'],data_hash=runs[0]['data_hash'],mining=runs[0]['repeat_pool_proof'],experiments=es,summary=summary,limitations=['Frozen repeatedly inspected test,not fresh confirmation','Extra uncapped source mining POPonly; repeat pool conditional distribution differs from natural global distribution','No hard loop guard; no listening/Mac/commercial certification'],installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
Path('training/reports/repeat-decision-personal-v22-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
for e in es:print(e['seed'],e['arm'],[(s['work'],s['stats']['longest_same_pitch_run']) for s in e['after_feedback'] if s['work']=='pop:428'])
