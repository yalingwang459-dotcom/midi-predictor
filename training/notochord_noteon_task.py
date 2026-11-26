"""Research next-NoteOn task: known velocity copied from observed last attack."""
import contextlib,io,random
import numpy as np
import torch
from .notochord_packed_context import features
from .studio_task_learning import flags

def cue_features(model,event_lists):
 captured=[]
 hook=model.h_proj.register_forward_hook(lambda module,args,output:captured.append(output))
 try:raw_features=features(model,event_lists)
 finally:hook.remove()
 assert len(captured)==1
 inst=model.instrument_emb(torch.ones(len(event_lists),1,dtype=torch.long));vel=torch.tensor([[float(ev[-2]['vel'])] for ev in event_lists]);assert bool((vel>0).all())
 base=captured[0]+inst
 return (base+model.vel_emb(vel)).tanh()[:,0,:],raw_features

def generate(model,case,core):
 history=[dict(e) for e in case['events']];history[0]['time']=0.;velocity=float(history[-2]['vel']);assert velocity>0;model.reset()
 for e in history:model.feed(**e)
 torch.manual_seed(case['seed']);np.random.seed(case['seed']);random.seed(case['seed']);pairs=[]
 on_cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={},vel=velocity,max_polyphony=1)
 off_cons=core.EventConstraints(note_on_map={},note_off_map={1:set(range(128))},vel=0.,max_polyphony=1)
 for _ in range(24):
  on=model.sample(cons=on_cons,order='ivpt',predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=off_cons,order='ivpt',predict_end=True).as_dict();model.feed(**off)
  assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']==velocity and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
 return dict(name=case['name'],suite=case['suite'],pairs=pairs,known_velocity_from_observed_prefix=velocity,flags=flags([p['on']['pitch'] for p in pairs]))

def native(model,cases,core):
 torch.set_num_threads(1)
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):return [generate(model,c,core) for c in cases]
