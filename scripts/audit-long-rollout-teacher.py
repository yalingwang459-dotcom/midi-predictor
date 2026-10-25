#!/usr/bin/env python3
"""Collect longer TRAIN-only failures and audit teacher departures; no test fitting."""
import collections,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np,torch
from training.train import load_data
from training.exposure_note_model import ExposureNoteModel
from training.long_rollout_context import rollout_states
from training.generated_teacher_context import observed_features
from training.teacher_next_pitch import context_events,predict_pitch
from training.multitrack_backend import MultitrackEngine


def run():
 out=Path('training/data/long-rollout-teacher-personal-v21')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 _,rows,data_hash=load_data('training/data/expanded-repertoire-personal-v16');source=Path('training/runs/generated-teacher-personal-v20/seed-42/teacher.pt')
 model=ExposureNoteModel();model.load_state_dict(torch.load(source,weights_only=True)['model']);model.eval();indices=[]
 rank=lambda v:hashlib.sha256(v.encode()).hexdigest()
 for style in ('classical','pop_song','traditional_tune'):
  groups={}
  for i,r in enumerate(rows['train']):
   if r['style']!=style or r['context_notes']<8:continue
   try:context_events(r)
   except ValueError:continue
   groups.setdefault(r['composition_id'],[]).append(i)
  for group in sorted(groups,key=rank)[:12]:
   ii=groups[group];long=[i for i in ii if rows['train'][i]['context_notes']>=20]
   indices.append(min(long or ii,key=lambda i:rank(rows['train'][i]['song_id']+':'+str(rows['train'][i]['source_target_start']))))
 if len(indices)!=36:raise ValueError('Need12distinct TRAINworks/style')
 roster=dict(data_hash=data_hash,student_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),train_indices=indices,
             selection='Before teacher inference,12TRAINcomposition groups/style by SHA256 order; prefer>=20observed notes else>=8; horizons8/16/24; full generated pitch/gap/duration/velocity/phase,causal26quarter/64note crop; no loop guard')
 (out/'roster.json').write_text(json.dumps(roster,indent=2)+'\n');states=[];rejected=[]
 for i in indices:
  for state in rollout_states(model,rows['train'][i]):
   state.update(source_index=i,style=rows['train'][i]['style'],composition_id=rows['train'][i]['composition_id'])
   try:context_events(state['row'])
   except ValueError as e:rejected.append({k:state[k] for k in ('source_index','step','style','same_pitch_run') }|dict(reason=str(e)));continue
   states.append(state)
 if not states:raise ValueError('No teacher-representable generated states')
 engine=MultitrackEngine(Path('training/runs/midi-model-verified/config.json'),Path('training/runs/midi-model-verified/model.safetensors'),'cpu');groups=collections.defaultdict(list)
 for i,s in enumerate(states):groups[s['row']['context_notes']].append(i)
 scores=torch.empty(len(states),128)
 for length,items in sorted(groups.items()):
  for a in range(0,len(items),4):
   batch=items[a:a+4];z,_=predict_pitch(engine,[states[j]['row'] for j in batch]);scores[batch]=z
  print(json.dumps(dict(context_notes=length,done=sum(len(v) for k,v in groups.items() if k<=length),total=len(states))),flush=True)
 x=torch.tensor([observed_features(s['row']) for s in states]);last=torch.tensor([s['last_pitch'] for s in states]);teacher=scores.argmax(-1)
 with torch.inference_mode():student=last+model(x)[0].argmax(-1)-127
 audit=[]
 for j,s in enumerate(states):
  audit.append({k:s[k] for k in ('source_index','style','composition_id','step','same_pitch_run')}|dict(student_repeats=bool(student[j]==last[j]),teacher_repeats=bool(teacher[j]==last[j]),teacher_repeat_probability=float(scores[j].softmax(-1)[last[j]])))
 summary={}
 for style in ('classical','pop_song','traditional_tune','all'):
  subset=[s for s in audit if (style=='all' or s['style']==style) and s['same_pitch_run']>=4]
  summary[style]=dict(long_run_states=len(subset),student_repeats=sum(s['student_repeats'] for s in subset),teacher_repeats=sum(s['teacher_repeats'] for s in subset))
 np.savez_compressed(out/'train.npz',x=x.numpy(),last=last.numpy(),teacher_logits=scores.numpy(),source_indices=np.array([s['source_index'] for s in states]),steps=np.array([s['step'] for s in states]))
 report=dict(roster=roster,teacher=engine.info,attempted_states=108,eligible_states=len(states),rejected=rejected,audit=audit,summary=summary,
             cache_sha256=hashlib.sha256((out/'train.npz').read_bytes()).hexdigest(),
             scope='TRAINONLYteacher audit,not new student training; nonrepeat teacher choices are not automatically musically correct; rejected timing conversions not clipped; no installers',
             installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');Path('training/reports/long-rollout-teacher-audit-v21.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
