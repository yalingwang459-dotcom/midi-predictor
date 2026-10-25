#!/usr/bin/env python3
"""Report every auxiliary future-task outcome, including rejected last states."""
import json,statistics,importlib.util,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.future_note_supervision import FutureNoteModel
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');runs=[json.loads(Path(f'training/runs/future-note-task-personal-v26/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=hash_ or r['future_label_proof']!=runs[0]['future_label_proof'] for r in runs):raise ValueError('Data mismatch')
 es=[e for r in runs for e in r['experiments']];summary={}
 for arm in ('main_only','future_task'):
  group=[e for e in es if e['arm']==arm];summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),same_pitch_sequence_rate=statistics.mean(v['stats']['same_pitch_rate'] for e in group for v in e['feedback']))
 f5=next(r for r in rows['test'] if r['song_id']=='pop:428' and r['context_notes']>=20);timed=[]
 for seed in (42,43,44):
  source=torch.load(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt',weights_only=True)['model']
  for arm in ('main_only','future_task'):
   for state in ('selected','last'):
    model=FutureNoteModel(source);path=Path(f'training/runs/future-note-task-personal-v26/seed-{seed}/{arm}'+('-last.pt' if state=='last' else '.pt'));model.load_state_dict(torch.load(path,weights_only=True)['model']);timed.append(dict(seed=seed,arm=arm,state=state,result=audit.raw_rollout(model,f5)))
 report=dict(data_hash=hash_,protocol=runs[0]['protocol'],future_label_proof=runs[0]['future_label_proof'],experiments=es,summary=summary,f5_timed=timed,scope='All raw argmax,no repeated-note rules or sampling; old inspected test and known F5case; no app/installer/music-quality certification',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/future-note-task-personal-v26-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
 for e in timed:print(e['seed'],e['arm'],e['state'],e['result']['time_adjacent_stats']['longest_same_pitch_run'])
if __name__=='__main__':main()
