"""Whole-trajectory source-versus-model contrast, with no runtime scoring rules.

Source continuations are weak corpus preferences, not human ratings of alternatives.
"""
import torch
from torch.nn import functional as F


def build_pairs(model,x,steps=24):
 if not 1<=steps<=24:raise ValueError('Invalid trajectory length')
 lengths=(x[:,:,2]>0).sum(-1);prefix=lengths-steps
 if (prefix<1).any():raise ValueError('Need observed prefix')
 rows=torch.arange(len(x),device=x.device);initial=x.clone();initial[torch.arange(64,device=x.device)[None,:]>=prefix[:,None]]=0
 positive=initial.clone();negative=initial.clone();ps=[];ns=[];py=[];ny=[];was_training=model.training
 try:
  model.eval()
  with torch.no_grad():
   for s in range(steps):
    end=prefix+s;source=x[rows,end];lp=positive[rows,end-1];ln=negative[rows,end-1];ps.append(positive.clone());ns.append(negative.clone());py.append(torch.stack((source[:,0]-lp[:,0]+127,source[:,3],source[:,2],source[:,4]),1))
    z=model(negative);pitch=ln[:,0]+z[0].argmax(-1)-127;gap=z[1][:,:49].argmax(-1);duration=1+z[2][:,1:97].argmax(-1);velocity=z[3].argmax(-1)
    if ((pitch<0)|(pitch>127)).any():raise ValueError('Invalid MIDI output')
    mid=ln[:,5]
    if ((mid<1)|(mid>64)).any():raise ValueError('Unverified meter')
    bar=((mid-1)//4+1)*96//torch.tensor((2,4,8,16),device=x.device)[(mid-1)%4];phase=(ln[:,6]+ln[:,2]+gap)%bar
    generated=torch.stack((pitch,pitch-ln[:,0]+127,duration,gap,velocity,mid,phase),1);ny.append(torch.stack((generated[:,1],gap,duration,velocity),1));positive=positive.clone();negative=negative.clone();positive[rows,end]=source;negative[rows,end]=generated
 finally:model.train(was_training)
 return {k:torch.stack(v,1) for k,v in (('positive_states',ps),('negative_states',ns),('positive_labels',py),('negative_labels',ny))}


def trajectory_scores(model,states,labels):
 if states.ndim!=4 or labels.shape!=(*states.shape[:2],4):raise ValueError('Misaligned trajectory')
 n,h=states.shape[:2];was_training=model.training
 try:
  # Disable dropout for reference-relative scoring; retain parameter gradients.
  model.eval();z=model(states.flatten(0,1));target=labels.flatten(0,1);logps=[F.log_softmax(a,-1).gather(1,target[:,j:j+1]).squeeze(1) for j,a in enumerate(z)]
  joint=torch.stack(logps).sum(0).reshape(n,h).sum(1);imitation=-(logps[0]+.25*sum(logps[1:])).reshape(n,h).mean(1)
  return joint,imitation
 finally:model.train(was_training)


def contrast_loss(positive,negative,ref_positive,ref_negative,beta=.1):
 if beta<=0 or positive.ndim!=1 or any(t.shape!=positive.shape for t in (negative,ref_positive,ref_negative)):raise ValueError('Invalid trajectory scores')
 margin=beta*((positive-negative)-(ref_positive-ref_negative));return -F.logsigmoid(margin).mean()
