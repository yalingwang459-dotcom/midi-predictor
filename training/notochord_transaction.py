"""Research-only CPU native preview transactions; caller serializes model access."""
import copy
import random
import numpy as np
import torch

def rng_state():
    return (torch.get_rng_state().clone(), copy.deepcopy(np.random.get_state()), random.getstate())

def restore_rng(s):
    torch.set_rng_state(s[0]); np.random.set_state(s[1]); random.setstate(s[2])

def snapshot(model):
    return dict(cell=model.get_state(), h=None if model.h is None else model.h.clone(),
                h_query=None if model.h_query is None else model.h_query.clone(),
                held_notes=copy.deepcopy(model.held_notes), current_time=model.current_time, step=model.step)

def restore(model, state):
    for name, tensor in state['cell'].items():
        getattr(model, name).copy_(tensor)
    for name in ('h', 'h_query'):
        value=state[name]; setattr(model,name,None if value is None else value.clone())
    model.held_notes=copy.deepcopy(state['held_notes'])
    model.current_time=state['current_time']; model.step=state['step']

class NativeTransaction:
    """Version invalidation protects preview against rebuild/accept; no GUI wiring."""
    def __init__(self, model, constraints):
        self.model=model; self.constraints=constraints; self.version=0; self.pending=None
    @torch.inference_mode()
    def rebuild(self, events):
        self.pending=None; self.version+=1; self.model.reset()
        for event in events:self.model.feed(**event)
    @torch.inference_mode()
    def preview(self):
        self.pending=None
        before=snapshot(self.model); outside_rng=rng_state()
        try:
            on=self.model.sample(cons=self.constraints,order='vtip',predict_end=True).as_dict()
            self.model.feed(**on)
            off=self.model.sample(cons=self.constraints,order='vtip',predict_end=True).as_dict()
            assert on['inst']==off['inst'] and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0
            self.model.feed(**off)
            pending=dict(version=self.version, events=copy.deepcopy([on,off]), state=snapshot(self.model))
        finally:
            restore(self.model,before);restore_rng(outside_rng)
        self.pending=pending
        return copy.deepcopy(pending['events'])
    def cancel(self):self.pending=None
    @torch.inference_mode()
    def accept(self):
        if self.pending is None or self.pending['version']!=self.version:
            raise RuntimeError('No current preview')
        p=self.pending; restore(self.model,p['state']);self.pending=None;self.version+=1
        return copy.deepcopy(p['events'])
