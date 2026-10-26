#!/usr/bin/env python3
"""Report complete-event history training, all seeds and fixed raw rollouts."""
import json,statistics,hashlib,importlib.util,sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.fresh_note_model import FreshNoteModel
spec=importlib.util.spec_from_file_location("audit",Path(__file__).with_name("merge-fresh-note-models.py"));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--horizon",type=int,choices=(4,24),default=4);horizon=parser.parse_args().horizon;family="event-history-personal-v31" if horizon==4 else "event-history-long-personal-v31"
 torch.set_num_threads(1);_,rows,data_hash=load_data('training/data/source-integrity-personal-v29')
 chosen=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  names=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda n:hashlib.sha256(n.encode()).hexdigest())[:2]
  for name in names:
   candidates=[r for r in rows['test'] if r['song_id']==name];chosen.append(next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes'])))
 runs=[json.loads(Path(f'training/runs/{family}/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=data_hash or r.get('horizon',4)!=horizon for r in runs):raise ValueError('Data mismatch')
 experiments=[e for r in runs for e in r['experiments']];summary={}
 for e in experiments:
  arm=e['arm'];seed=e['seed'];model=FreshNoteModel();model.load_state_dict(torch.load(f'training/runs/{family}/seed-{seed}/{arm}.pt',weights_only=True)['model'])
  e['raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
  model.load_state_dict(torch.load(f'training/runs/{family}/seed-{seed}/{arm}-last.pt',weights_only=True)['model']);e['unselected_last_raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
  expected_histories=416*(12 if horizon==4 else 3)
  if any(e['counts'][k]!=v for k,v in {'histories':expected_histories,'generated_events':expected_histories*horizon,'supervised_steps':expected_histories*(horizon+1)}.items()):raise ValueError('Training exposure counts mismatch')
 for arm in ('teacher_forced','self_fed'):
  group=[e for e in experiments if e['arm']==arm]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Missing seeds')
  summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['test']['by_style'][s]['pitch_accuracy'] for e in group) for s in ('classical','pop_song','traditional_tune')},last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),f5_contiguous_runs=[e['f5_timed']['time_adjacent_stats']['longest_same_pitch_run'] for e in group])
 paired_deltas=[next(e for e in r['experiments'] if e['arm']=='self_fed')['test']['macro_style_pitch_accuracy']-next(e for e in r['experiments'] if e['arm']=='teacher_forced')['test']['macro_style_pitch_accuracy'] for r in runs]
 report=dict(horizon=horizon,paired_macro_accuracy_deltas=paired_deltas,data_hash=runs[0]['data_hash'],protocol=runs[0]['protocol'],initial_checkpoint_sha256={str(r['seed']):r['initial_sha256'] for r in runs},summary=summary,experiments=experiments,scope='Source-ordinal expert continuation labels may not fit divergent self-fed histories; v29 source annotations only partially repaired. Previously inspected test and known F5 case are not fresh musicality evidence. Raw greedy one-event prediction, no output corrections.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path(f'training/reports/{family}-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
