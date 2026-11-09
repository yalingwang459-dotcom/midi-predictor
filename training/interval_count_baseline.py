"""TRAIN-only interpolated interval counts, a diagnostic next-pitch baseline."""
from collections import Counter,defaultdict
import numpy as np


def history(tokens, order=4):
    selected=tokens[-64:]
    if not selected or selected[-1]['pitch'] is None:raise ValueError('Prefix must end in observed attack')
    pitches=[t['pitch'] for t in selected if t['pitch'] is not None]
    if any(not isinstance(p,int) or not 0<=p<=127 for p in pitches):raise ValueError('Invalid MIDI pitch')
    return tuple(b-a for a,b in zip(pitches,pitches[1:]))[-order:] if order else ()


class IntervalCounts:
    def __init__(self,order=4,prior_mass=8.,uniform_mass=1.):
        if order<0 or order>4 or prior_mass<=0 or uniform_mass<=0:raise ValueError('Invalid baseline settings')
        self.order=order;self.prior_mass=prior_mass;self.uniform_mass=uniform_mass
        self.tables=[defaultdict(Counter) for _ in range(order+1)];self.cache={}

    def fit(self,rows,weighted_ids):
        for i,weight in weighted_ids:
            if weight<=0:raise ValueError('Nonpositive source weight')
            r=rows[i];h=history(r['observed'],self.order);target=r['target']['pitch']-r['observed'][-1]['pitch']+127
            if not 0<=target<255:raise ValueError('Invalid source interval')
            for n in range(min(len(h),self.order)+1):self.tables[n][h[-n:] if n else ()][target]+=weight
        self.cache.clear();return self

    def distribution(self,h,order):
        key=(tuple(h[-order:]) if order else (),order)
        if key in self.cache:return self.cache[key]
        base=np.full(255,self.uniform_mass/255,dtype=np.float64);counts=self.tables[0][()]
        for label,value in counts.items():base[label]+=value
        base/=sum(counts.values())+self.uniform_mass
        for n in range(1,min(len(h),order)+1):
            c=self.tables[n].get(tuple(h[-n:]))
            if c:
                out=base*self.prior_mass
                for label,value in c.items():out[label]+=value
                base=out/(sum(c.values())+self.prior_mass)
        base.setflags(write=False);self.cache[key]=base;return base

    def probabilities(self,tokens,order=None):
        order=self.order if order is None else order
        if not 0<=order<=self.order:raise ValueError('Invalid order')
        p=self.distribution(history(tokens,self.order),order).copy();anchor=tokens[-1]['pitch'];pitches=anchor+np.arange(255)-127;p[(pitches<0)|(pitches>127)]=0;p/=p.sum();return p

    def payload(self):
        return dict(order=self.order,prior_mass=self.prior_mass,uniform_mass=self.uniform_mass,
                    tables=[[dict(context=list(context),counts=sorted(counts.items())) for context,counts in sorted(table.items())] for table in self.tables])

    @classmethod
    def from_payload(cls,payload):
        model=cls(payload['order'],payload['prior_mass'],payload['uniform_mass'])
        if len(payload['tables'])!=model.order+1:raise ValueError('Invalid count table depth')
        for depth,table in enumerate(payload['tables']):
            for entry in table:
                context=tuple(entry['context'])
                if len(context)!=depth or context in model.tables[depth]:raise ValueError('Invalid duplicate/context length')
                values=dict(entry['counts'])
                if len(values)!=len(entry['counts']) or any(not 0<=k<255 or not np.isfinite(v) or v<=0 for k,v in values.items()):raise ValueError('Invalid stored counts')
                model.tables[depth][context]=Counter(values)
        return model
