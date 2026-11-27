"""Source-timed, three-pitch self-feedback for TRAIN recovery, never inference repair."""
import torch
from training.relative_note_model_v329 import logits
KEYS=('pitch','interval','numeric','lengths')

def source_features(tensors,ids):return {k:tensors[k][ids].clone() for k in KEYS}

def rebuild(pitch,numeric,lengths):
 pos=torch.arange(16)[None];valid=pos<lengths[:,None];p=pitch.clone().masked_fill(~valid,0);inter=torch.full_like(p,255);inter[:,1:]=p[:,1:]-p[:,:-1]+127;inter.masked_fill_(~valid,255)
 return dict(pitch=p,interval=inter,numeric=numeric.clone().masked_fill(~valid[:,:,None],0),lengths=lengths.clone())

def generated_history(model,tensors,ids,steps=3):
 source=source_features(tensors,ids);assert bool((source['lengths']>steps).all());p=source['pitch'].clone();rows=torch.arange(len(ids));was=model.training;model.eval()
 with torch.inference_mode():
  for k in range(steps):
   lengths=source['lengths']-steps+k;features=rebuild(p,source['numeric'],lengths);prediction=logits(model,features,list(range(len(ids))))[1].argmax(-1);p[rows,lengths]=prediction
 model.train(was);out=rebuild(p,source['numeric'],source['lengths']);valid=torch.arange(16)[None]<source['lengths'][:,None];changed=(out['pitch']!=source['pitch'])&valid;last=source['lengths']-1
 stats=dict(histories=len(ids),generated_notes=len(ids)*steps,changed_notes=int(changed.sum()),changed_last_notes=int(changed[rows,last].sum()))
 return out,stats
