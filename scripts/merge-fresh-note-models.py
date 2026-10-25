#!/usr/bin/env python3
"""Summarize independent predictors and audit complete raw-note timing without guards."""
import json,statistics,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.fresh_note_model import FreshNoteModel
from training.exposure_note_model import ExposureNoteModel
from training.interval_note_model import unpack
from training.temporal_note_model import features
from training.melody_policy import horizontal_stats


def raw_rollout(model,row):
 notes,_=unpack(row);ts=[list(t) for t in row['observed_timing']];made=[];model.eval()
 with torch.inference_mode():
  for _ in range(24):
   z=model(torch.tensor([features(notes,ts,64)]));pitch=notes[-1][2]+int(z[0].argmax())-127;gap=int(z[1][0,:49].argmax());dur=1+int(z[2][0,1:97].argmax());vel=min(127,int(z[3].argmax())*8+4)
   note=(notes[-1][0]+notes[-1][3]+gap,0,pitch,dur,vel);mid,phase=ts[-1];n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];ts.append([mid,(phase+notes[-1][3]+gap)%(n*96//d)]);notes.append(note);made.append(note)
 p=[n[2] for n in made]
 return dict(generated_events=made,pitch_sequence_stats=horizontal_stats(p),time_adjacent_stats=horizontal_stats(p,events=made))


def main():
 torch.set_num_threads(1);_,rows,h=load_data('training/data/expanded-repertoire-personal-v16');runs=[json.loads(Path(f'training/runs/fresh-note-personal-v25/{a}-{s}/evaluation.json').read_text()) for a in ('gru','attention') for s in (42,43,44)]
 if any(r['data_hash']!=h for r in runs):raise ValueError('Data mismatch')
 summary={}
 for architecture in ('gru','attention'):
  group=[r for r in runs if r['architecture']==architecture];summary[architecture]=dict(parameters=group[0]['parameters'],selected_epochs=[r['selected_epoch'] for r in group],pitch_accuracy=statistics.mean(r['test']['macro_style_pitch_accuracy'] for r in group),by_style={s:statistics.mean(r['test']['by_style'][s]['pitch_accuracy'] for r in group) for s in ('classical','pop_song','traditional_tune')},parent_retention=[r['parent_retention_gate'] for r in group],pitch_sequence_same_rate=statistics.mean(v['stats']['same_pitch_rate'] for r in group for v in r['feedback']))
 timed=[];selected=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  ids=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:2]
  for ident in ids:
   candidates=[r for r in rows['test'] if r['song_id']==ident];selected.append(next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes'])))
 for seed in (42,43,44):
  p=ExposureNoteModel();p.load_state_dict(torch.load(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt',weights_only=True)['model'])
  timed.append(dict(seed=seed,architecture='parent_v20',prompts=[dict(work=r['song_id'],result=raw_rollout(p,r)) for r in selected]))
 for run in runs:
  a=run['architecture'];seed=run['seed'];m=FreshNoteModel(a);m.load_state_dict(torch.load(f'training/runs/fresh-note-personal-v25/{a}-{seed}/best.pt',weights_only=True)['model'])
  timed.append(dict(seed=seed,architecture=a,prompts=[dict(work=r['song_id'],result=raw_rollout(m,r)) for r in selected]))
 report=dict(protocol=runs[0]['protocol'],data_hash=h,summary=summary,experiments=runs,raw_time_feedback=timed,scope='Independent encoders/heads,plain argmax only,no F5training or decode correction; repeatedly inspected test,not fresh generalization/listening/Mac certification',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/fresh-note-personal-v25-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
 for e in timed:print(e['architecture'],e['seed'],[(r['work'],r['result']['time_adjacent_stats']['longest_same_pitch_run']) for r in e['prompts'] if r['work']=='pop:428'])
if __name__=='__main__':main()
