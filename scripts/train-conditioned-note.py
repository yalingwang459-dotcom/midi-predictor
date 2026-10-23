"""Fixed-budget structural-condition experiment, no desktop replacement."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.conditioned_note_model import ConditionedNoteModel,conditioned_dataset,mask_conditions
from training.interval_note_model import IntervalNoteModel
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--baseline',required=True);p.add_argument('--epochs',type=int,default=12);a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise ValueError('输出非空，未覆盖')
a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(42)
manifest,rows,data_hash=load_data(a.data);data={s:conditioned_dataset(r) for s,r in rows.items()};model=ConditionedNoteModel();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
logs=[];best=float('inf');steps=0;started=time.perf_counter()

def evaluate(split,model,conditioned=True,single_line=True):
 x,y,last,prior,ids,c=data[split];pred=[];nll=0;model.eval()
 with torch.inference_mode():
  for i in range(0,len(x),256):
   output=model(x[i:i+256],mask_conditions(c[i:i+256],single_line=single_line)) if conditioned else model(x[i:i+256])
   z=output[0];nll+=float(F.cross_entropy(z,y[i:i+256,0],reduction='sum'));pred.extend((z.argmax(-1)-127).tolist())
 pred=torch.tensor(pred);actual=y[:,0]-127;motion=last-prior;linear=(last+motion).clamp(0,127)-last
 metrics={}
 for group,mask in dict(all=torch.ones(len(x),dtype=torch.bool),turns=actual*motion<0,leaps=actual.abs()>=5).items():
  if mask.any():metrics[group]=dict(examples=int(mask.sum()),pitch_accuracy=float((pred[mask]==actual[mask]).float().mean()),repeat_accuracy=float((actual[mask]==0).float().mean()),linear_accuracy=float((actual[mask]==linear[mask]).float().mean()))
 return nll/len(x),metrics

for epoch in range(a.epochs):
 model.train();x,y,_,_,_,c=data['train'];order=torch.randperm(len(x))
 for i in range(0,len(x),128):
  idx=order[i:i+128];output=model(x[idx],mask_conditions(c[idx],random_mask=True));loss=sum(F.cross_entropy(z,y[idx,j]) for j,z in enumerate(output))
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();steps+=1
 val,_=evaluate('validation',model);entry=dict(epoch=epoch+1,steps=steps,validation_single_line_pitch_nll=val,seconds=time.perf_counter()-started);logs.append(entry);print(json.dumps(entry),flush=True)
 if val<best:
  best=val;torch.save(dict(model=model.state_dict(),model_type='score-conditioned-gru',epoch=epoch+1,step=steps,data_hash=data_hash),a.out/'best.pt')
checkpoint=torch.load(a.out/'best.pt',weights_only=True);model.load_state_dict(checkpoint['model']);_,single=evaluate('test',model);_,with_score=evaluate('test',model,single_line=False)
baseline=IntervalNoteModel();baseline.load_state_dict(torch.load(a.baseline,weights_only=True,map_location='cpu')['model']);_,base=evaluate('test',baseline,False)
report=dict(dataset=manifest,parameters=sum(p.numel() for p in model.parameters()),selected_epoch=checkpoint['epoch'],selected_steps=checkpoint['step'],logs=logs,
 test_single_line_unknown_harmony=single,test_with_observed_other_staves=with_score,clean_unconditioned_baseline_same_examples=base,
 conditions='past-note signatures/meter/beat, optionally known past fermata/sounding other voices; no future target fields',
 limitations=['No explicit major/minor labels in this corpus','No true phrase-position or functional-harmony supervision','Existing held-out work was previously inspected, not an untouched independent benchmark','Per-note accuracy cannot certify free-running music'],
 installed_in_desktop=False,music_quality_verified=False)
(a.out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('dataset','logs')},indent=2))
