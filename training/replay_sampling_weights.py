"""TRAIN-only source-mixture importance weights; absent from inference."""
from fractions import Fraction

def source_measures(cohorts,silence,duration):
    if len(cohorts)!=5:raise ValueError('Expected five original cohorts')
    p={};q={}
    def add(target,ids,slots):
        if not ids or len(ids)!=len(set(ids)) or any(not isinstance(i,int) or i<0 for i in ids):raise ValueError('Invalid source cohort')
        amount=Fraction(slots,128*len(ids))
        for i in ids:target[i]=target.get(i,Fraction(0))+amount
    for ids,original,retained in zip(cohorts,[32,32,32,16,16],[20,20,24,16,16]):add(p,ids,original);add(q,ids,retained)
    if not set(silence).issubset(p) or not set(duration).issubset(p):raise ValueError('Replay rows must belong to original TRAIN support')
    add(q,silence,16);add(q,duration,16)
    if set(p)!=set(q) or sum(p.values())!=1 or sum(q.values())!=1:raise ValueError('Invalid normalized source mixture')
    return p,q

def importance_by_source(cohorts,silence,duration):
    p,q=source_measures(cohorts,silence,duration)
    return {i:float(p[i]/q[i]) for i in p}
