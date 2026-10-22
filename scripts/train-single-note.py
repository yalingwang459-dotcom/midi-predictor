"""Train/evaluate a compact one-note model. Does not install it into the DAW."""
import argparse,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.model import ModelConfig
from training.train import train,load_data
from training.predict import load_checkpoint
from training.tokenizer import TOKENS,tid,decode_event
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
p.add_argument('--steps',type=int,default=600);p.add_argument('--evaluate-only',action='store_true');p.add_argument('--threads',type=int,default=4)
a=p.parse_args();torch.set_num_threads(a.threads)
if not a.evaluate_only:
 train(a.data,a.out,cfg=ModelConfig(dim=128,layers=3,heads=4,context=100),epochs=3,batch_size=32,max_steps=a.steps,device='cpu')
model,checkpoint,device=load_checkpoint(Path(a.out)/'best.pt','cpu')
manifest,rows,_=load_data(a.data)
# Deterministic evenly spaced held-out targets, not selected for good predictions.
test=rows['test'];selected=[test[i*len(test)//256] for i in range(min(256,len(test)))]
results=[];latency=[]
with torch.inference_mode():
 for row in selected:
  start=time.perf_counter();context=row['tokens'][:row['target_start']];target=decode_event(row['tokens'][row['target_start']:-1])
  previous=[decode_event(context[i:i+5]) for i in range(len(context)-1-5*row['context_notes'],len(context)-1,5)]
  minimum=max(pos+duration for pos,track,pitch,duration,velocity in previous)
  logits,cache=model(torch.tensor([context]),use_cache=True);generated=[]
  for phase in range(5):
   names=['POS_','TRACK_','PITCH_','DUR_','VEL_'];allowed=[i for i,name in enumerate(TOKENS) if name.startswith(names[phase])]
   if phase==0:allowed=[i for i in allowed if minimum<=int(TOKENS[i][4:])<768]
   if phase==1:allowed=[tid('TRACK_0')]
   if phase==3:allowed=[i for i in allowed if int(TOKENS[i][4:])+int(TOKENS[generated[0]][4:])<=768]
   if not allowed:break
   chosen=allowed[int(logits[0,-1,allowed].argmax())];generated.append(chosen)
   if phase<4:logits,cache=model(torch.tensor([[chosen]]),past=cache,use_cache=True)
  latency.append((time.perf_counter()-start)*1000)
  if len(generated)!=5:raise ValueError('无有效完整音符')
  event=decode_event(generated)
  results.append(dict(predicted=list(event),actual=list(target),previous_pitch=row['previous_pitch']))
n=len(results);repeat=sum(r['actual'][2]==r['previous_pitch'] for r in results)/n
accuracy=sum(r['predicted'][2]==r['actual'][2] for r in results)/n
report=dict(task='single_next_note',parameters=sum(p.numel() for p in model.parameters()),trained_steps=checkpoint['step'],dataset=manifest,
            evaluated_examples=n,selection='evenly spaced held-out test targets; test work disjoint from training and validation',
            free_running_pitch_accuracy=accuracy,repeat_last_pitch_accuracy=repeat,
            predicted_repeat_rate=sum(r['predicted'][2]==r['previous_pitch'] for r in results)/n,
            actual_repeat_rate=repeat,beats_start_mae=sum(abs(r['predicted'][0]-r['actual'][0])/24 for r in results)/n,
            latency_ms=dict(median=sorted(latency)[n//2],p95=sorted(latency)[int(n*.95)]),
            scope='Linux CPU 4 threads, loaded model, excludes HTTP/UI; not M1 certification',
            beats_repeat_baseline=accuracy>repeat,music_quality_verified=False,installed_in_desktop=False,examples=results[:12])
path=Path(a.out)/'next-note-evaluation.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('dataset','examples')},indent=2))
