"""Compare released tensors vs clean-data research checkpoint, no installation."""
import argparse,collections,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from safetensors.torch import load_file
from training.interval_note_model import IntervalNoteModel,dataset,features
from training.train import load_data
from training.melody_policy import horizontal_stats
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2);manifest,rows,_=load_data(a.data);x,y,last,prior,_=dataset(rows['test']);checkpoint=torch.load(a.candidate,map_location='cpu',weights_only=True)
results=[]
for name,state in [('released-v2',load_file('training/weights/interval-note-v2.safetensors')),('clean-data-candidate',checkpoint['model'])]:
 model=IntervalNoteModel();model.load_state_dict(state,strict=True);model.eval();pred=[]
 with torch.inference_mode():
  for begin in range(0,len(x),256):pred.extend((model(x[begin:begin+256])[0].argmax(-1)-127).tolist())
 predicted=torch.tensor(pred);actual=y[:,0]-127;motion=last-prior;linear=(last+motion).clamp(0,127)-last
 metrics={}
 for group,mask in dict(all=torch.ones(len(x),dtype=torch.bool),turns=actual*motion<0,leaps=actual.abs()>=5,nonrepeated=actual!=0).items():
  if mask.any():metrics[group]=dict(examples=int(mask.sum()),pitch_accuracy=float((predicted[mask]==actual[mask]).float().mean()),repeat_accuracy=float((actual[mask]==0).float().mean()),linear_accuracy=float((actual[mask]==linear[mask]).float().mean()))
 rollouts=[]
 for label,seed in [('chromatic-down',[72,71,70]),('two-same',[79,79]),('motif',[60,64,67,64,60,64,67])]:
  events=[(i*12,0,p,12,76) for i,p in enumerate(seed)]
  with torch.inference_mode():
   for _ in range(24):
    pitch,gap,duration,velocity=model(torch.tensor([features(events)]))
    next_pitch=events[-1][2]+int(pitch.argmax())-127
    rest=int(gap[0,:49].argmax());length=1+int(duration[0,1:97].argmax());v=int(velocity.argmax())*8+4
    events.append((events[-1][0]+events[-1][3]+rest,0,next_pitch,length,v))
  rollouts.append(dict(prompt=label,pitches=[e[2] for e in events],stats=horizontal_stats([e[2] for e in events])))
 results.append(dict(model=name,test=metrics,rollouts=rollouts))
report=dict(dataset=manifest,models=results,selected_candidate_epoch=checkpoint['epoch'],selected_candidate_steps=checkpoint['step'],
 scope='Same clean first-staff held-out examples; no musical rules, penalties, phrase planning or new synthetic training data',
 limitations=['Old held-out work has already been inspected; not a fresh independent benchmark','Cleaning and staff restriction both changed; not causal isolation of a single bug','Exact note accuracy is not musical quality; inspect free-running loops separately'],installed_in_desktop=False,music_quality_verified=False)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
for r in results:print(r['model'],r['test']['all']);print([dict(prompt=x['prompt'],stats=x['stats']) for x in r['rollouts']])
