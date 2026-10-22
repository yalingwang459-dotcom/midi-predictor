"""Train compact next-note model; evaluate turns/leaps separately from repetitions.
Research only. Does not change desktop inference or download updates.
"""
import argparse,collections,hashlib,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.interval_note_model import IntervalNoteModel,dataset
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=12);p.add_argument('--batch-size',type=int,default=128)
a=p.parse_args();out=Path(a.out)
if out.exists() and any(out.iterdir()):raise SystemExit('输出目录非空，未覆盖旧模型')
out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.manual_seed(42);random.seed(42)
manifest,rows,data_hash=load_data(a.data);splits={s:dataset(r) for s,r in rows.items()}
model=IntervalNoteModel();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
parameters=sum(p.numel() for p in model.parameters());best=float('inf');logs=[];started=time.perf_counter();steps=0

def evaluate(split,details=False):
 x,y,last,prior,ids=splits[split];model.eval();loss=0;predictions=[]
 with torch.inference_mode():
  for i in range(0,len(x),256):
   logits=model(x[i:i+256]);loss+=float(F.cross_entropy(logits[0],y[i:i+256,0],reduction='sum'))
   predictions.extend(logits[0].argmax(-1).tolist())
 predicted=torch.tensor(predictions)-127;actual=y[:,0]-127;motion=last-prior
 masks=dict(all=torch.ones(len(x),dtype=torch.bool),repeated=actual==0,
            nonrepeated=actual!=0,turns=(actual*motion)<0,continues=(actual*motion)>0,leaps=actual.abs()>=5)
 report={}
 for name,mask in masks.items():
  if not mask.any():continue
  # Linear interval continuation, clipped only to valid MIDI.
  naive=(last+motion).clamp(0,127)-last
  report[name]=dict(examples=int(mask.sum()),pitch_accuracy=float((predicted[mask]==actual[mask]).float().mean()),
      repeat_last_accuracy=float((actual[mask]==0).float().mean()),
      continue_last_interval_accuracy=float((naive[mask]==actual[mask]).float().mean()))
 return loss/len(x),report if details else None

for epoch in range(a.epochs):
 model.train();order=torch.randperm(len(splits['train'][0]));total=0
 x,y,*_=splits['train']
 for begin in range(0,len(order),a.batch_size):
  idx=order[begin:begin+a.batch_size];logits=model(x[idx]);loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(logits))
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();steps+=1;total+=float(loss.detach())
 val,_=evaluate('validation');entry=dict(epoch=epoch+1,steps=steps,validation_pitch_nll=val,elapsed_seconds=time.perf_counter()-started);logs.append(entry);print(json.dumps(entry),flush=True)
 if val<best:
  best=val;torch.save(dict(model=model.state_dict(),model_type='interval-note-gru',step=steps,epoch=epoch+1,parameters=parameters,data_hash=data_hash),out/'best.pt')
 (out/'progress.json').write_text(json.dumps(logs,indent=2))
checkpoint=torch.load(out/'best.pt',weights_only=True);model.load_state_dict(checkpoint['model']);model.eval()
_,validation=evaluate('validation',True);_,test=evaluate('test',True)
latencies=[]
with torch.inference_mode():
 probe=splits['validation'][0][:1]
 for _ in range(10):model(probe)
 for _ in range(100):
  t=time.perf_counter();model(probe);latencies.append((time.perf_counter()-t)*1000)
report=dict(model_type='interval-note-gru',parameters=parameters,checkpoint_bytes=(out/'best.pt').stat().st_size,
      training_steps=steps,selected_steps=checkpoint['step'],selected_epoch=checkpoint['epoch'],dataset=manifest,
      selection='minimum validation pitch NLL; test evaluated only after fixed training schedule',validation=validation,test=test,
      latency_ms=dict(median=sorted(latencies)[50],p95=sorted(latencies)[95]),
      scope='Linux CPU 4 threads, loaded model only; not Mac GUI/MPS/8GB verification',
      limitations=['Same test work was previously inspected in v1; not a new untouched benchmark','Classical independent staff excerpts; no pop/R&B or user style training','Exact original-note accuracy is not perceived musical quality','No phrase-boundary supervision or human preference training','Only one validation work and one test work'],
      installed_in_desktop=False,music_quality_verified=False,logs=logs)
(out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('dataset','logs')},indent=2))
