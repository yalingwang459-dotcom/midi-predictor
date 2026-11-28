"""Replace half of source anchors by actual new source cells with identical kind and length."""
import collections,torch
from training.direct_anchor_v374 import complete_draws

def paired_draws(old,new,seed):
 base=complete_draws(len(old),seed+3000);replacement=[list(x) for x in base];pools=collections.defaultdict(lambda:collections.defaultdict(list))
 for j,v in enumerate(new):pools[v['kind'],v['length']][v['group']].append(j)
 g=torch.Generator().manual_seed(seed+378000);workqueues={key:[] for key in pools};rowqueues={};offset=len(old)
 for batch in replacement:
  for slot in range(1,32,2):
   original=old[batch[slot]];cell=(original['kind'],original['length']);groups=sorted(pools[cell])
   if not workqueues[cell]:workqueues[cell]=[groups[i] for i in torch.randperm(len(groups),generator=g).tolist()]
   work=workqueues[cell].pop();key=(cell,work);ids=pools[cell][work]
   if not rowqueues.get(key):rowqueues[key]=[ids[i] for i in torch.randperm(len(ids),generator=g).tolist()]
   batch[slot]=offset+rowqueues[key].pop()
 return base,replacement
