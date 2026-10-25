"""Whole observed melody and its next-note target transposed together, no clipping."""
import torch


def transpose_examples(x,y,shift):
 if type(shift) is not int or not -12<=shift<=12:raise ValueError('Invalid transposition')
 lengths=(x[:,:,2]>0).sum(-1)
 if (lengths==0).any():raise ValueError('Empty context')
 valid=x[:,:,2]>0;last=x[torch.arange(len(x)),lengths-1,0];target=last+y[:,0]-127
 pitches=x[:,:,0]+shift;eligible=(((pitches>=0)&(pitches<=127))|~valid).all(-1)&(target+shift>=0)&(target+shift<=127)
 result=x[eligible].clone();mask=result[:,:,2]>0;result[:,:,0]=torch.where(mask,result[:,:,0]+shift,result[:,:,0])
 return result,y[eligible].clone(),eligible


def augment_batch(x,y,generator,probability=.5):
 if not 0<=probability<=1:raise ValueError('Invalid augmentation probability')
 result=x.clone();attempt=torch.rand(len(x),generator=generator)<probability;choices=torch.tensor([-5,-4,-3,-2,-1,1,2,3,4,5]);shifts=choices[torch.randint(len(choices),(len(x),),generator=generator)];changed=0;rejected=0
 for shift in choices.tolist():
  ids=torch.where(attempt&(shifts==shift))[0]
  if not len(ids):continue
  transposed,_,valid=transpose_examples(x[ids],y[ids],shift);result[ids[valid]]=transposed;changed+=int(valid.sum());rejected+=int((~valid).sum())
 return result,dict(attempted=int(attempt.sum()),changed=changed,rejected_range=rejected)
