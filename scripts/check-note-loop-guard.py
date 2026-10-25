#!/usr/bin/env python3
"""Regression on previously failing fixed prompts; decoding rule, not retraining."""
import importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.exposure_note_model import ExposureNoteModel
from training.temporal_note_model import dataset
from training.train import load_data
from training.note_loop_guard import apply_loop_guard
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)

class Guarded(torch.nn.Module):
 def __init__(self,base):super().__init__();self.base=base;self.triggered=0
 def forward(self,x):
  z=self.base(x);pitch=z[0].clone();lengths=(x[:,:,2]>0).sum(-1)
  for i,n in enumerate(lengths.tolist()):
   observed=x[i,:n,0].tolist();indices=torch.arange(128)-observed[-1]+127
   events=[]
   for j,p in enumerate(observed):
    onset=0 if not events else events[-1][0]+events[-1][3]+int(x[i,j,3])
    events.append((onset,0,p,int(x[i,j,2]),80))
   next_start=events[-1][0]+events[-1][3]+int(z[1][i,:49].argmax())
   adjusted,proof=apply_loop_guard(pitch[i,indices],observed,notes=events,next_start=next_start)
   if proof['triggered']:self.triggered+=1;pitch[i,indices]=adjusted
  return [pitch,*z[1:]]

def run():
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');data=dataset(rows['test'],64);result=[]
 for seed in (42,43,44):
  base=ExposureNoteModel();base.load_state_dict(torch.load(f'training/runs/retention-distill-personal-v17/seed-{seed}/retention.pt',weights_only=True)['model']);base.eval()
  old=h.feedback(base,rows['test']);guard=Guarded(base);new=h.feedback(guard,rows['test'])
  if any(z['stats']['longest_same_pitch_run']>4 for z in new):raise ValueError('Same-pitch cap regression')
  result.append(dict(seed=seed,before_feedback=old,after_feedback=new,before_test=h.evaluate(base,data,rows['test']),after_test=h.evaluate(guard,data,rows['test'])))
 report=dict(data_hash=hash_,intervention='Default opt-out decoding cap4,on existing v17weights,no training; previously inspected failure prompts',
             experiments=result,installed_on_user_mac=False,mac_build_verified=False,music_quality_verified=False,
             scope='Only bounds consecutive identical pitches; does not prevent alternating loops or establish musicality; deliberate long repetitions require disabling guard')
 out=Path('training/reports/note-loop-guard-regression.json');out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 for e in result:
  print(e['seed'],[(a['work'],a['stats']['longest_same_pitch_run'],b['stats']['longest_same_pitch_run']) for a,b in zip(e['before_feedback'],e['after_feedback']) if a['work']=='pop:428'],e['before_test']['macro_style_pitch_accuracy'],e['after_test']['macro_style_pitch_accuracy'])
if __name__=='__main__':run()
