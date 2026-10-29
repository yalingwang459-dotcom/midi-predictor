"""Semi-Markov periodic-motif predictor: learned total span and learned exit.
The episode grammar represents repetition; it does not modify another model's
next-note scores. The unbounded duration distribution is fitted from complete source episodes.
"""
import copy,hashlib,json,math
import torch
from torch import nn
from .capacity_note_model import CapacityNoteModel
from .temporal_note_model import features

def seed_length(period):return 1 if period==1 else 2*period-1

def primitive(motif):
 return not any(len(motif)%d==0 and all(v==motif[i%d] for i,v in enumerate(motif)) for d in range(1,len(motif)))

def detect(notes):
 pitches=[n[2] for n in notes];n=len(pitches);candidates=[]
 for p in range(1,5):
  if n<seed_length(p):continue
  start=max(0,n-p)
  while start>0 and pitches[start-1]==pitches[start-1+p]:start-=1
  motif=pitches[start:start+p]
  if len(motif)==p and n-start>=seed_length(p) and primitive(motif):candidates.append((n-start,-p,start,motif))
 _,negative,start,motif=max(candidates)
 return -negative,start,motif

def length_nll(location,scale,total,period):
 lower=(total.float()-.5-location)/scale;upper=lower+1/scale
 log_mass=torch.nn.functional.logsigmoid(upper)+torch.nn.functional.logsigmoid(-lower)+torch.log(-torch.expm1(-1/scale))
 minimum=torch.where(period==1,torch.ones_like(period),2*period-1)
 return -torch.where(total==minimum,torch.nn.functional.logsigmoid(upper),log_mass)

class MotifPlanModel(CapacityNoteModel):
 def __init__(self,warm_state=None):
  super().__init__(160)
  if warm_state is not None:self.load_state_dict(warm_state,strict=True)
  self.period=nn.Embedding(5,160);nn.init.zeros_(self.period.weight)
  # A discrete logistic duration has unbounded positive-integer support.
  # No empirical maximum count or manual repeat ceiling enters decoding.
  self.length_location=nn.Linear(160,4);nn.init.zeros_(self.length_location.weight);nn.init.constant_(self.length_location.bias,-1.05)
  self.length_scale=nn.Parameter(torch.full((4,),-.5));self.exit_pitch=self.absolute_pitch;del self.absolute_pitch;self.count_projection=nn.Linear(1,160,bias=False);nn.init.zeros_(self.count_projection.weight);self.inside_heads=copy.deepcopy(self.event_heads)
 def forward(self,x,period):
  lengths=(x[:,:,2]>0).sum(-1);e=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],-1);e=e+self.timing_projection(torch.cat((self.meter(x[:,:,5]),self.phase(x[:,:,6])),-1));e=self.input_projection(e)+self.positions;valid=torch.arange(64,device=x.device)[None,:]<lengths[:,None];s=self.encoder(e,src_key_padding_mask=~valid);h=self.norm(s[torch.arange(len(x),device=x.device),lengths-1])+self.period(period)
  minimum=torch.where(period==1,torch.ones_like(period),2*period-1);location=minimum+torch.nn.functional.softplus(self.length_location(h).gather(1,(period-1)[:,None]).squeeze(1));scale=torch.nn.functional.softplus(self.length_scale[period-1])+1e-4
  return dict(hidden=h,location=location,scale=scale,inside=[head(h) for head in self.inside_heads],exit=[head(h) for head in self.event_heads])
 def exit_logits(self,hidden,lengths,references):
  # This head predicts the jump AFTER an episode ends. Continuing the motif is
  # encoded in its learned duration, not in its exit-symbol vocabulary.
  h=hidden+self.count_projection(torch.log1p(lengths.float())[:,None]);z=self.exit_pitch(h);return z.scatter(1,references[:,None],-1e9)

def signature(notes,timing):return hashlib.sha256(json.dumps([notes[-64:],timing[-64:]],separators=(',',':')).encode()).hexdigest()
def next_phase(note,phase,gap):
 mid,p=phase;n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];return [mid,(p+note[3]+gap)%(n*96//d)]

def duration_quantile(location,scale,period,age,u):
 """Inverse CDF of the learned censored discrete logistic, conditional on age.

 No temperature, repeat threshold or count cap. The whole duration is drawn
 once, not resampled as a continue/stop hazard after each accepted note.
 """
 if not (math.isfinite(location) and math.isfinite(scale) and scale>0 and 0<u<1):raise ValueError('Invalid learned duration distribution')
 minimum=seed_length(period)
 log_survival=math.log1p(-u)
 if age>minimum:
  z=(age-.5-location)/scale
  log_survival-=max(z,0)+math.log1p(math.exp(-abs(z)))
 log_cdf=math.log(-math.expm1(log_survival)) if log_survival>-math.log(2) else math.log1p(-math.exp(log_survival))
 value=location+scale*(log_cdf-log_survival)
 return max(age,minimum,math.floor(value+.5))


@torch.inference_mode()
def suggest(m,notes,timing,state=None):
 if not notes or len(notes)!=len(timing):raise ValueError('Unaligned context')
 current=signature(notes,timing)
 if state and current==state['context_signature']:return tuple(state['suggestion']),state
 p,start,motif=detect(notes);accepted=state is not None and current==state['accepted_context_signature']
 reuse=accepted and state['was_inside'] and state['period']==p
 if reuse:plan=state['plan'];age=state['observed_age']+1;motif=state['motif']
 else:
  age=len(notes)-start;end=start+seed_length(p);x=torch.tensor([features(notes[:end],timing[:end],64)]);z=m(x,torch.tensor([p]));strategy=getattr(m,'duration_strategy','mode')
  if strategy=='posterior':
   key=signature(notes[:end],timing[:end])+':'+str(p)+':'+str(getattr(m,'duration_seed',0));bits=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')>>11;u=min((bits+.5)/2**53,math.nextafter(1.,0.));sampled=duration_quantile(float(z['location'][0]),float(z['scale'][0]),p,seed_length(p),u);total=max(age,sampled)
  elif strategy=='mode':total=max(age,int(torch.round(z['location'][0])))
  else:raise ValueError('Unknown declared duration policy')
  references=torch.tensor([motif[total%p]]);logits=m.exit_logits(z['hidden'],torch.tensor([total]),references);selected_exit=int(logits.argmax())
  def rhythm(heads):return [int(heads[0][0,:49].argmax()),1+int(heads[1][0,1:97].argmax()),min(127,int(heads[2].argmax())*8+4)]
  plan=dict(total_length=total,exit_pitch=selected_exit,inside_rhythm=rhythm(z['inside']),exit_rhythm=rhythm(z['exit']))
 inside=age<plan['total_length'];pitch=motif[age%p] if inside else plan['exit_pitch'];gap,dur,vel=plan['inside_rhythm' if inside else 'exit_rhythm'];event=(notes[-1][0]+notes[-1][3]+gap,0,pitch,dur,vel);phase=next_phase(notes[-1],timing[-1],gap)
 result=dict(context_signature=current,accepted_context_signature=signature(notes+[event],timing+[phase]),suggestion=list(event),observed_age=age,period=p,motif=motif,was_inside=inside,plan=plan)
 return event,result
