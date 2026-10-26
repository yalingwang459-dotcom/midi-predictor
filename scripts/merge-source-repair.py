#!/usr/bin/env python3
"""Report every source repair arm and seed without test-selected decoding."""
import json,statistics,hashlib,importlib.util,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.fresh_note_model import FreshNoteModel
spec=importlib.util.spec_from_file_location("audit",Path(__file__).with_name("merge-fresh-note-models.py"));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
 torch.set_num_threads(1);_,rows,data_hash=load_data('training/data/expanded-repertoire-personal-v16')
 chosen=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  names=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda n:hashlib.sha256(n.encode()).hexdigest())[:2]
  for name in names:
   candidates=[r for r in rows['test'] if r['song_id']==name];chosen.append(next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes'])))
 runs=[json.loads(Path(f'training/runs/source-repair-personal-v30/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=data_hash for r in runs):raise ValueError('Data mismatch')
 experiments=[e for r in runs for e in r['experiments']];summary={}
 for e in experiments:
  arm=e['arm'];seed=e['seed'];model=FreshNoteModel();model.load_state_dict(torch.load(f'training/runs/source-repair-personal-v30/seed-{seed}/{arm}.pt',weights_only=True)['model'])
  e['raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
 for arm in ('control','repaired'):
  group=[e for e in experiments if e['arm']==arm]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Missing seeds')
  summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['test']['by_style'][s]['pitch_accuracy'] for e in group) for s in ('classical','pop_song','traditional_tune')},last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),f5_contiguous_runs=[e['f5_timed']['time_adjacent_stats']['longest_same_pitch_run'] for e in group])
 reproducibility=[]
 for run in runs:
  previous=json.loads(Path(f"training/runs/transposition-personal-v27/seed-{run['seed']}/evaluation.json").read_text())['experiments'][0]
  current=next(e for e in run['experiments'] if e['arm']=='control')
  reproducibility.append(dict(seed=run['seed'],control_log_max_nll_difference=max(abs(a['validation_nll']-b['validation_nll']) for a,b in zip(current['logs'],previous['logs'])),test_accuracy_difference=current['test']['macro_style_pitch_accuracy']-previous['test']['macro_style_pitch_accuracy']))
 deltas=[next(e for e in r['experiments'] if e['arm']=='repaired')['test']['macro_style_pitch_accuracy']-next(e for e in r['experiments'] if e['arm']=='control')['test']['macro_style_pitch_accuracy'] for r in runs]
 report=dict(control_reproducibility=reproducibility,paired_macro_accuracy_deltas=deltas,data_hash=runs[0]['data_hash'],repaired_data_hash=runs[0]['repaired_data_hash'],protocol=runs[0]['protocol'],initial_checkpoint_sha256={str(r['seed']):r['initial_sha256'] for r in runs},summary=summary,experiments=experiments,scope='Original versus repaired TRAIN folk source preprocessing, same initial checkpoint and budget; POP annotations unchanged and legacy holdouts imperfect. Previously inspected test/known F5 case are not fresh musicality evidence. Raw greedy one-event prediction, no output corrections.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/source-repair-personal-v30-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
