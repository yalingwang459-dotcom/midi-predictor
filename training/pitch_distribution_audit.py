"""Describe fixed conditional distributions; never a generation policy."""
import torch

def describe(logits):
 p=torch.softmax(logits,dim=-1);values,ids=p.topk(2,dim=-1);steps=torch.arange(255,device=p.device)-127
 return dict(mode_interval=int(ids[0])-127,mode_probability=float(values[0]),runner_up_margin=float(values[0]-values[1]),entropy_nats=float(-(p*p.clamp_min(1e-30).log()).sum()),negative_mass=float(p[:127].sum()),zero_mass=float(p[127]),positive_mass=float(p[128:].sum()),expected_interval=float((p*steps).sum()))

def js_divergence(left,right):
 p,q=torch.softmax(left,dim=-1),torch.softmax(right,dim=-1);middle=(p+q)/2
 return float(.5*((p*(p.clamp_min(1e-30).log()-middle.clamp_min(1e-30).log())).sum()+(q*(q.clamp_min(1e-30).log()-middle.clamp_min(1e-30).log())).sum()))

def aggregate(records):
 if not records:return dict(n=0)
 return dict(n=len(records),mode_negative_fraction=sum(r['mode_interval']<0 for r in records)/len(records),mode_zero_fraction=sum(r['mode_interval']==0 for r in records)/len(records),mode_positive_fraction=sum(r['mode_interval']>0 for r in records)/len(records),mean_mode_probability=sum(r['mode_probability'] for r in records)/len(records),mean_runner_up_margin=sum(r['runner_up_margin'] for r in records)/len(records),mean_entropy_nats=sum(r['entropy_nats'] for r in records)/len(records),mean_expected_interval=sum(r['expected_interval'] for r in records)/len(records),mean_negative_mass=sum(r['negative_mass'] for r in records)/len(records))

def trajectory_onsets(events):
 pitches=[e['pitch'] for e in events];same=next((i for i in range(max(0,len(pitches)-23)) if len(set(pitches[i:i+24]))==1),None);cycle=None
 for i in range(len(pitches)):
  for period in range(2,9):
   if i+3*period<=len(pitches) and pitches[i:i+period]==pitches[i+period:i+2*period]==pitches[i+2*period:i+3*period]:cycle=dict(start=i,period=period);break
  if cycle is not None:break
 return dict(first_same24_window_start=same,first_pitch_cycle_three_repetitions=cycle,first_physical_midi_bound_attack=next((i for i,p in enumerate(pitches) if p in (0,127)),None))
