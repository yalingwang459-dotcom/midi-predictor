"""Learned pitch-duration joint logits, with a matched separable control."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from .register_written_attack import RegisterWrittenModel
from .adjacent_written_attack import adjacent_features
from .observed_meter import advance,vector

class JointPitchDuration(RegisterWrittenModel):
 def __init__(self,durations,waits,mode,rank=8):
  super().__init__(durations,waits)
  if mode not in ['separable','coupled']:raise ValueError('Invalid joint mode')
  self.mode=mode;self.rank=rank;self.pitch_factors=nn.Parameter(torch.randn(255,rank));self.duration_factors=nn.Parameter(torch.randn(durations,rank));self.gate=nn.Linear(48,rank);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
 def encode(self,x,lengths):
  z=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:9]],-1);packed=nn.utils.rnn.pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False);_,h=self.rnn(packed);return h[-1]
 def scores(self,x,lengths,anchors):
  h=self.encode(x,lengths);z=[head(h) for head in self.heads];g=self.gate(h);pitches=anchors[:,None]+torch.arange(255,device=x.device)[None,:]-127;p=z[0].masked_fill((pitches<0)|(pitches>127),-1e9)
  if self.mode=='coupled':interaction=torch.einsum('br,pr,dr->bpd',g,self.pitch_factors,self.duration_factors)/math.sqrt(self.rank)
  else:interaction=((g@self.pitch_factors.T)[:,:,None]+(g@self.duration_factors.T)[:,None,:])/math.sqrt(2*self.rank)
  return p[:,:,None]+z[2][:,None,:]+interaction,z[1],z[3]
 def forward(self,x,lengths,anchors):
  return self.scores(x,lengths,anchors)
 def predict(self,x,lengths,anchors):
  joint,role,wait=self.scores(x,lengths,anchors);n=joint.shape[-1];pair=joint.flatten(1).argmax(-1);return torch.stack([pair//n,role.argmax(-1),pair%n,wait.argmax(-1)],-1)

def restore(ck,durations,waits,mode,seed):
 torch.manual_seed(seed+17000);model=JointPitchDuration(durations,waits,mode);missing=model.load_state_dict(ck['model'],strict=False);assert set(missing.missing_keys)=={'pitch_factors','duration_factors','gate.weight','gate.bias'} and not missing.unexpected_keys
 core=[p for n,p in model.named_parameters() if n not in ['pitch_factors','duration_factors'] and not n.startswith('gate.')];opt=torch.optim.AdamW(core,lr=.001);opt.load_state_dict(copy.deepcopy(ck['optimizer']));opt.add_param_group({'params':[model.pitch_factors,model.duration_factors,*model.gate.parameters()]});return model,opt

def loss(model,x,n,y,anchors):
 joint,role,wait=model.scores(x,n,anchors);return F.cross_entropy(joint.flatten(1),y[:,0]*joint.shape[-1]+y[:,2])+.3*F.cross_entropy(role,y[:,1])+.3*F.cross_entropy(wait,y[:,3])

def evaluate(model,rows,ids,views,dv,wv):
 from .register_written_attack import batch
 correct=[0]*4;both=all4=0;nll=0.;model.eval()
 with torch.no_grad():
  for at in range(0,len(ids),128):
   x,n,y,a=batch(rows,ids[at:at+128],views,dv,wv);j,r,w=model.scores(x,n,a);d=j.shape[-1];pair=j.flatten(1).argmax(-1);pred=torch.stack([pair//d,r.argmax(-1),pair%d,w.argmax(-1)],-1);correct=[v+int((pred[:,k]==y[:,k]).sum()) for k,v in enumerate(correct)];both+=int(((pred[:,0]==y[:,0])&(pred[:,2]==y[:,2])).sum());all4+=int((pred==y).all(-1).sum());nll+=float(F.cross_entropy(j.flatten(1),y[:,0]*d+y[:,2],reduction='sum')+F.cross_entropy(r,y[:,1],reduction='sum')+F.cross_entropy(w,y[:,3],reduction='sum'))
 return dict(n=len(ids),pitch_accuracy=correct[0]/len(ids),role_accuracy=correct[1]/len(ids),duration_accuracy=correct[2]/len(ids),wait_accuracy=correct[3]/len(ids),pitch_duration_accuracy=both/len(ids),joint_accuracy=all4/len(ids),event_nll=nll/len(ids))

def rollout(model,row,timing,state,durations,waits):
 context=list(row['observed']);timing=list(timing);meter=state['meter'];phase=state['phase_quarters'];events=[];stopped=None;model.eval()
 with torch.no_grad():
  for _ in range(96):
   features=[a+b+[0. if token['pitch'] is None else token['pitch']/127.] for a,b,token in zip(adjacent_features(context),timing,context)];x=torch.tensor([features]);p,r,d,w=[int(v) for v in model.predict(x,torch.tensor([len(context)]),torch.tensor([context[-1]['pitch']]))[0]]
   if d==0 or w==0:stopped='unknown_timing_class';break
   phase=advance(meter,phase,context[-1]);token=dict(role='grace' if r else 'note',pitch=context[-1]['pitch']+p-127,written_duration_quarters=durations[d]);assert 0<=token['pitch']<=127
   if waits[w]!='0':
    rest=dict(role='rest',pitch=None,written_duration_quarters=waits[w]);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
   context.append(token);timing.append(vector(meter,phase));context=context[-64:];timing=timing[-64:];events.append(dict(**token,wait_quarters=waits[w]))
 return dict(events=events,stopped=stopped,same24=any(len({e['pitch'] for e in events[i:i+24]})==1 for i in range(max(0,len(events)-23))))
