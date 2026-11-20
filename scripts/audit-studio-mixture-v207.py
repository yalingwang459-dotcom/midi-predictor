#!/usr/bin/env python3
"""Distribution under the actual work/line/position sampler; no model load."""
import json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates
from training.repertoire_midi_trial import admit_repertoire

def weighted(lines,old):
 groups={}
 for line in lines:groups.setdefault(line['work'],[]).append(line)
 components=[(line,1/len(groups)/len(group)) for group in groups.values() for line in group] if old else [(line,1/len(lines)) for line in lines]
 interval=Counter();conditional={n:dict(context_mass=0.,continue_mass=0.) for n in (3,6)}
 for line,weight in components:
  pitches=[x['pitch'] for x in line['notes']];delta=[b-a for a,b in zip(pitches,pitches[1:])];n=len(delta)
  for i,d in enumerate(delta):
   interval[str(d)]+=weight/n
   for length in conditional:
    previous=delta[max(0,i-length):i]
    if len(previous)==length and (all(v>0 for v in previous) or all(v<0 for v in previous)):
     conditional[length]['context_mass']+=weight/n;conditional[length]['continue_mass']+=weight/n*int((d>0 and previous[-1]>0) or(d<0 and previous[-1]<0))
 return dict(interval_mass=dict(interval),same_pitch_target_mass=interval.get('0',0.),direction_contexts=conditional)

def main():
 old,_,_=load_candidates(ROOT);new,_=admit_repertoire(ROOT);a=weighted(old,True);b=weighted(new,False);mixtures=[]
 for ratio in (0.,.1,.25,.5):
  conditions=[]
  for n in (3,6):
   den=(1-ratio)*a['direction_contexts'][n]['context_mass']+ratio*b['direction_contexts'][n]['context_mass'];num=(1-ratio)*a['direction_contexts'][n]['continue_mass']+ratio*b['direction_contexts'][n]['continue_mass'];conditions.append(dict(previous_same_direction_intervals=n,context_mass=den,continuation_probability=num/den if den else None))
  mixtures.append(dict(new_ratio=ratio,same_pitch_target_mass=(1-ratio)*a['same_pitch_target_mass']+ratio*b['same_pitch_target_mass'],direction_conditions=conditions))
 out=dict(old_sampler=a,new_sampler=b,mixtures=mixtures,new_optimizer_updates=0,scope='Expected work/line/position-weighted distribution. Incoming true-source direction context, not necessarily all visible under short suffix sampling. This describes the training distribution; it does not prove the sole cause of generated loops or aesthetic inferiority of exercises.10%work rounding rotates by step, slight finite-run imbalance not represented here.');(ROOT/'training/reports/studio-mixture-v207-source-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(mixtures,indent=2))
if __name__=='__main__':main()
