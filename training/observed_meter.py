"""Observed score-meter state with exact main-clock replay; never grace offsets."""
import math
from fractions import Fraction

def vector(meter,phase):
 bar=Fraction(meter[0]*4,meter[1]);angle=2*math.pi*float(Fraction(phase)%bar/bar)
 return [math.sin(angle),math.cos(angle),meter[0]/16,meter[1]/16,math.log1p(float(bar))]

def timing_trace(tokens,trace):
 if len(tokens)!=len(trace) or not tokens:raise ValueError('Invalid event trace')
 meter=trace[0]['meter'];bar=Fraction(meter[0]*4,meter[1]);phase=Fraction(trace[0]['bar_position_quarters'])%bar;result=[];states=[];resets=[]
 for index,(token,event) in enumerate(zip(tokens,trace)):
  # Current note placement and explicit meter/partial layout are OBSERVED score
  # state. Correct cumulative replay only when that current placement declares a
  # different bar position. Never inspect a later event to set an earlier phase.
  current=event['meter'];current_bar=Fraction(current[0]*4,current[1]);observed=Fraction(event['bar_position_quarters'])%current_bar
  if current!=meter or phase%current_bar!=observed:
   resets.append(dict(event_index=index,from_phase=str(phase),to_phase=str(observed),meter=current));meter=current;phase=observed;bar=current_bar
  states.append(dict(meter=meter,phase_quarters=str(phase%bar)));result.append(vector(meter,phase))
  if token['role']!='grace':phase=(phase+Fraction(token['written_duration_quarters']))%bar
 return result,states,resets

def advance(meter,phase,token):
 return Fraction(phase) if token['role']=='grace' else (Fraction(phase)+Fraction(token['written_duration_quarters']))%Fraction(meter[0]*4,meter[1])
