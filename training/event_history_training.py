"""Full-event self-fed versus teacher-forced TRAIN continuations, ordinal source labels.

Labels are alternative expert continuations, not proof they fit every generated history.
No future source attributes are passed to the self-fed predictor.
"""
import torch
from torch.nn import functional as F


def continuation_loss(model,x,y,steps=4,self_fed=True):
 if not 1<=steps<=24:raise ValueError('Invalid horizon')
 lengths=(x[:,:,2]>0).sum(-1)
 if (lengths<=steps).any():raise ValueError('Nonempty source prefix required')
 rows=torch.arange(len(x),device=x.device);prefix_lengths=lengths-steps;history=x.clone();history[torch.arange(64,device=x.device)[None,:]>=prefix_lengths[:,None]]=0
 actual_pitch=x[rows,lengths-1,0]+y[:,0]-127;losses=[];counts=dict(histories=len(x),supervised_steps=0,generated_events=0,changed_pitch=0,changed_gap=0,changed_duration=0,changed_velocity=0);was_training=model.training
 try:
  for step in range(steps+1):
   end=prefix_lengths+step;last=history[rows,end-1];source_index=end.clamp(max=63)
   if step<steps:
    source=x[rows,source_index];pitch=source[:,0];gap=source[:,3];duration=source[:,2];velocity=source[:,4]
   else:pitch=actual_pitch;gap=y[:,1];duration=y[:,2];velocity=y[:,3]
   target=torch.stack((pitch-last[:,0]+127,gap,duration,velocity),1)
   model.train(was_training);z=model(history);losses.append(F.cross_entropy(z[0],target[:,0])+.25*sum(F.cross_entropy(a,target[:,j]) for j,a in enumerate(z[1:],1)));counts['supervised_steps']+=len(x)
   if step==steps:break
   # Same inference pass in both arms; teacher arm discards the sampled event.
   model.eval()
   with torch.no_grad():pred=model(history);p=last[:,0]+pred[0].argmax(-1)-127;g=pred[1][:,:49].argmax(-1);d=1+pred[2][:,1:97].argmax(-1);v=pred[3].argmax(-1)
   if ((p<0)|(p>127)).any():raise ValueError('Invalid generated pitch')
   counts['generated_events']+=len(x)
   for key,a,b in (('changed_pitch',p,pitch),('changed_gap',g,gap),('changed_duration',d,duration),('changed_velocity',v,velocity)):counts[key]+=int((a!=b).sum())
   if self_fed:
    mid=last[:,5]
    if ((mid<1)|(mid>64)).any():raise ValueError('Unverified meter cannot be extrapolated')
    numerator=(mid-1)//4+1;denominator=torch.tensor((2,4,8,16),device=x.device)[(mid-1)%4];bar=numerator*96//denominator;phase=(last[:,6]+last[:,2]+g)%bar
    event=torch.stack((p,p-last[:,0]+127,d,g,v,mid,phase),1)
   else:event=source
   # A clone prevents overwriting input tensors retained for autograd.
   history=history.clone();history[rows,end]=event
 finally:model.train(was_training)
 return torch.stack(losses).mean(),counts
