#!/usr/bin/env python3
"""Report complete-event history training, all seeds and fixed raw rollouts."""
import json,statistics,hashlib,importlib.util,sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.fresh_note_model import FreshNoteModel
from training.trajectory_diagnostics import repetition_runs
spec=importlib.util.spec_from_file_location("audit",Path(__file__).with_name("merge-fresh-note-models.py"));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
 family="trajectory-margin-personal-v35"
 torch.set_num_threads(1);_,rows,data_hash=load_data('training/data/source-integrity-personal-v29')
 chosen=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  names=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda n:hashlib.sha256(n.encode()).hexdigest())[:2]
  for name in names:
   candidates=[r for r in rows['test'] if r['song_id']==name];chosen.append(next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes'])))
 runs=[json.loads(Path(f'training/runs/{family}/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=data_hash for r in runs):raise ValueError('Data mismatch')
 if any(r['cache']['indices']!=runs[0]['cache']['indices'] or r['cache']['pairs']!=768 for r in runs):raise ValueError('Source pair selection drift')
 experiments=[e for r in runs for e in r['experiments']];summary={}
 for e in experiments:
  arm=e['arm'];seed=e['seed'];model=FreshNoteModel();model.load_state_dict(torch.load(f'training/runs/{family}/seed-{seed}/{arm}.pt',weights_only=True)['model'])
  e['raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
  model.load_state_dict(torch.load(f'training/runs/{family}/seed-{seed}/{arm}-last.pt',weights_only=True)['model']);e['unselected_last_raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
 for arm in ('relative','absolute'):
  group=[e for e in experiments if e['arm']==arm]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Missing seeds')
  summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['test']['by_style'][s]['pitch_accuracy'] for e in group) for s in ('classical','pop_song','traditional_tune')},last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),f5_contiguous_runs=[e['f5_timed']['time_adjacent_stats']['longest_same_pitch_run'] for e in group])
 paired_deltas=[next(e for e in r['experiments'] if e['arm']=='absolute')['test']['macro_style_pitch_accuracy']-next(e for e in r['experiments'] if e['arm']=='relative')['test']['macro_style_pitch_accuracy'] for r in runs]
 for e in experiments:
  for key in ('raw_time_feedback','unselected_last_raw_time_feedback'):
   for prompt in e[key]:
    events=prompt['result']['generated_events'];labels=[]
    for i,n in enumerate(events):
     labels.append([127 if i==0 else n[2]-events[i-1][2]+127,0 if i==0 else n[0]-events[i-1][0]-events[i-1][3],n[3],0])
    prompt['result']['structural_runs']=repetition_runs(labels)
 report=dict(paired_macro_accuracy_deltas=paired_deltas,data_hash=runs[0]['data_hash'],protocol=runs[0]['protocol'],initial_checkpoint_sha256={str(r['seed']):r['initial_sha256'] for r in runs},cache_provenance={str(r['seed']):r['cache'] for r in runs},summary=summary,experiments=experiments,scope='Whole-trajectory source-versus-epoch-refreshed-generated corpus preference is not a human rating of musical quality; source and alternative scored under their own histories. Source-selected TRAIN pairs; relative versus absolute normalized margins; both refreshed, no negative repetition filter. Previously inspected test/known F5 case are not fresh musicality evidence; raw greedy,no runtime scorer or correction.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path(f'training/reports/{family}-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
