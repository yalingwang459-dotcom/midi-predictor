"""Training-only deterministic diagnostic subset; never aesthetic selection."""
import hashlib,json
from collections import defaultdict
import torch

def feature_key(view):
 return hashlib.sha256(torch.tensor(view,dtype=torch.float32).numpy().tobytes()).hexdigest()

def choose_subset(rows,views,train_ids,count=32,min_context=8):
 pools=defaultdict(list)
 for i in train_ids:
  if len(rows[i]['observed'])<min_context:continue
  identity=(rows[i]['canonical_work'],rows[i]['source_line'],rows[i]['source_target_event_index'])
  digest=hashlib.sha256(json.dumps(identity).encode()).hexdigest();pools[rows[i]['canonical_work']].append((digest,i))
 for work in pools:pools[work].sort()
 chosen=[];seen=set();work_order=sorted(pools);positions={w:0 for w in work_order}
 while len(chosen)<count:
  progress=False
  for work in work_order:
   while positions[work]<len(pools[work]):
    _,i=pools[work][positions[work]];positions[work]+=1;key=feature_key(views[i])
    if key in seen:continue
    seen.add(key);chosen.append(i);progress=True;break
   if len(chosen)==count:break
  if not progress:raise ValueError('Not enough unique training-only inputs')
 return chosen
