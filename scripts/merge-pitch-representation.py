#!/usr/bin/env python3
"""Report every representation arm and seed without test-selected decoding."""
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
 runs=[json.loads(Path(f'training/runs/pitch-representation-personal-v28/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=data_hash for r in runs):raise ValueError('Data mismatch')
 experiments=[e for r in runs for e in r['experiments']];summary={}
 for e in experiments:
  arm=e['arm'];seed=e['seed'];model=FreshNoteModel(pitch_representation=arm);model.load_state_dict(torch.load(f'training/runs/pitch-representation-personal-v28/seed-{seed}/{arm}.pt',weights_only=True)['model'])
  e['raw_time_feedback']=[dict(work=r['song_id'],result=audit.raw_rollout(model,r)) for r in chosen]
 for arm in ('absolute','relative'):
  group=[e for e in experiments if e['arm']==arm]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Missing seeds')
  summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['test']['by_style'][s]['pitch_accuracy'] for e in group) for s in ('classical','pop_song','traditional_tune')},last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),f5_contiguous_runs=[e['f5_timed']['time_adjacent_stats']['longest_same_pitch_run'] for e in group])
 report=dict(data_hash=runs[0]['data_hash'],protocol=runs[0]['protocol'],initial_checkpoint_sha256={str(r['seed']):r['initial_sha256'] for r in runs},summary=summary,experiments=experiments,scope='Warm absolute-trained encoder may favor absolute representation; relative head has more parameters; previously inspected test and known F5 case are not fresh musicality evidence. Raw greedy one-event prediction, no output corrections.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/pitch-representation-personal-v28-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
