"""Read-only signed-mass diagnostics. No decoding or music acceptance rule."""
import math

def tail_direction(pitches):
 if len(pitches)<2:return 0,0
 last=pitches[-1]-pitches[-2];sign=(last>0)-(last<0)
 if not sign:return 0,0
 run=0
 for a,b in zip(pitches[-2::-1],pitches[:0:-1]):
  d=b-a
  if (d>0)-(d<0)!=sign:break
  run+=1
 return sign,run

def describe(probabilities,pitches):
 if len(probabilities)!=255 or not pitches:raise ValueError('255 probabilities and observed pitches required')
 p=list(map(float,probabilities))
 if any(not math.isfinite(x) or x<0 for x in p) or abs(sum(p)-1)>1e-6:raise ValueError('Normalized finite probabilities required')
 sign,run=tail_direction(pitches);chosen=max(range(255),key=lambda i:p[i]);interval=chosen-127
 mass=[sum(p[:127]),p[127],sum(p[128:])];modal_sign=max(range(3),key=lambda i:mass[i])-1
 return dict(tail_sign=sign,tail_run=run,modal_interval=interval,modal_probability=p[chosen],modal_sign=modal_sign,sign_mass=mass,modal_note_disagrees_with_modal_sign=((interval>0)-(interval<0))!=modal_sign,continues_tail=bool(sign and interval*sign>0),tail_probability=mass[sign+1] if sign else None,invalid_MIDI_mass=sum(x for i,x in enumerate(p) if not 0<=pitches[-1]+i-127<=127),entropy_nats=-sum(x*math.log(x) for x in p if x>0))
