"""Untruncated T=1 categorical sampling; no history/range/repeat-based filtering."""
import torch

def categorical(logits,u):
 if logits.ndim!=1 or not 0<=u<1:raise ValueError('Invalid categorical draw')
 p=logits.double().softmax(-1)
 if not torch.isfinite(p).all():raise ValueError('Invalid probability distribution')
 cdf=p.cumsum(-1);cdf[-1]=1.0  # numerical roundoff only
 return int(torch.searchsorted(cdf,torch.tensor(u,dtype=cdf.dtype,device=cdf.device),right=True))

def select_heads(logits,mode,draws=None):
 if len(logits)!=5 or mode not in ('greedy','pitch_sample','all_sample'):raise ValueError('Invalid decoder arm')
 if mode!='greedy' and (draws is None or len(draws)!=5):raise ValueError('Five precommitted uniforms required')
 classes=[];stats=[]
 for k,z in enumerate(logits):
  z=z[0];p=z.double().softmax(-1);sample=mode=='all_sample' or mode=='pitch_sample' and k==0;c=categorical(z,float(draws[k])) if sample else int(z.argmax());classes.append(c);stats.append(dict(selected_probability=float(p[c]),max_probability=float(p.max()),entropy_nats=float(-(p*p.clamp_min(1e-300).log()).sum())))
 return classes,stats
