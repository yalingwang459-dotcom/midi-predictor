"""TRAIN-source transition replay. No inference rule or target alteration."""
from fractions import Fraction
REPLACEMENT_SLOTS=tuple(list(range(8,14))+list(range(24,30))+list(range(40,46))+list(range(56,62))+list(range(68,72))+list(range(84,88)))

def transition_pools(rows,train_indices):
    if not train_indices or len(set(train_indices))!=len(train_indices):raise ValueError('Expected unique TRAIN indices')
    silence=[];duration=[]
    for i in train_indices:
        if not isinstance(i,int) or not 0<=i<len(rows):raise ValueError('Invalid TRAIN index')
        row=rows[i];observed=row['observed']
        if not observed or observed[-1]['pitch'] is None:raise ValueError('Expected final observed attack')
        if sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0))>0:silence.append(i)
        if Fraction(row['target']['written_duration_quarters'])!=Fraction(observed[-1]['written_duration_quarters']):duration.append(i)
    if not silence or not duration:raise ValueError('Both genuine transition pools required')
    return silence,duration

def replay_batch(background,silence16,duration16):
    if len(background)!=128 or len(silence16)!=16 or len(duration16)!=16:raise ValueError('Invalid replay batch')
    result=list(background)
    for pair,slot in enumerate(REPLACEMENT_SLOTS):result[slot]=silence16[pair//2] if pair%2==0 else duration16[pair//2]
    return result
