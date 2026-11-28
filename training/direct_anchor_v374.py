"""Actual first-target features, complete coverage draws and identifiable TRAIN diagnostics."""
import collections,hashlib,torch
from training.macro_note_model_v324 import note_arrays
from training.observed_progress_v357 import history_progress
KEYS=('pitch','interval','numeric','lengths','progress')
def initial_views(rows):
 views=[];features=[]
 for r in rows:
  for length in r['allowed_lengths']:
   h=r['input'][-length:];p,i,n,l=note_arrays(h);features.append(dict(pitch=p,interval=i,numeric=n,lengths=torch.tensor(l),progress=history_progress(h)[0],target=torch.tensor(r['positive'][0]['pitch'])));views.append(dict(source_position=r['source_position'],group=r['group'],kind=r['kind'],length=length))
 return views,{k:torch.stack([f[k] for f in features]) for k in features[0]}
def feature_hash(f,j):return hashlib.sha256(b''.join(f[k][j].numpy().tobytes() for k in KEYS)).hexdigest()
def oracle(views,f):
 groups=collections.defaultdict(list)
 for j in range(len(views)):groups[feature_hash(f,j)].append(j)
 unambiguous=set(j for ids in groups.values() if len({int(f['target'][j]) for j in ids})==1 for j in ids);summary={}
 for length in (2,4,8,16):
  relevant=[ids for ids in groups.values() if views[ids[0]]['length']==length];summary[str(length)]=dict(n=sum(map(len,relevant)),distinct_inputs=len(relevant),conflicting_inputs=sum(len({int(f['target'][j]) for j in ids})>1 for ids in relevant),exact_label_ceiling=sum(max(collections.Counter(int(f['target'][j]) for j in ids).values()) for ids in relevant),unambiguous_views=sum(j in unambiguous for ids in relevant for j in ids))
 return summary,unambiguous

def complete_draws(n,seed):
 g=torch.Generator().manual_seed(seed+375000);stream=[]
 while len(stream)<12800:stream.extend(torch.randperm(n,generator=g).tolist())
 return [stream[k:k+32] for k in range(0,12800,32)]

def fit(model,f,views,unambiguous):
 model.eval();pred=[];nll=[]
 with torch.inference_mode():
  for start in range(0,len(views),128):
   q={k:x[start:start+128] for k,x in f.items()};h=model.encode(**{k:q[k] for k in KEYS});last=q['pitch'][torch.arange(len(h)),q['lengths']-1];z=model.pitch_logits(h,last);pred.extend(z.argmax(-1).tolist());nll.extend(torch.nn.functional.cross_entropy(z,q['target'],reduction='none').tolist())
 out={}
 for length in (2,4,8,16):
  for kind in ('repeat_exit','repeat_continue'):
   for subset in ('all','unambiguous'):
    ids=[j for j,v in enumerate(views) if v['length']==length and v['kind']==kind and (subset=='all' or j in unambiguous)]
    if ids:out[f'L{length}/{kind}/{subset}']=dict(n=len(ids),exact_pitch=sum(pred[j]==int(f['target'][j]) for j in ids),predicts_same=sum(pred[j]==int(f['pitch'][j,f['lengths'][j]-1]) for j in ids),pitch_nll=sum(nll[j] for j in ids)/len(ids))
 return out
