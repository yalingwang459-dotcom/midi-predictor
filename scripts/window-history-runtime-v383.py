"""Shared raw one-note decoding and test adapters for the matched16/64 history experiment."""
import gzip,importlib.util,json,sys,collections
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('base380',ROOT/'scripts/train-context-coverage-v380.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base)
from training.history_window_v383 import arrays
from training.studio_task_learning import flags
from training.direct_anchor_v374 import feature_hash
legacy_generate=base.p.p.n.generate

def history(case):
 return [dict(pitch=a['pitch'],velocity=a['vel'],duration_quarters=str(Q(str(b['time']))*Q(4,3)),wait_quarters='0' if k==0 else str(Q(str(a['time']))*Q(4,3))) for k,(a,b) in enumerate(zip(case['events'][::2],case['events'][1::2]))]
def append(h,z):h.append(dict(pitch=z['on']['pitch'],velocity=z['on']['vel'],duration_quarters=str(Q(str(z['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(z['on']['time']))*Q(4,3))))
def generate(model,case,vocab,policy,steps=24):
 h=history(case);rng=torch.Generator().manual_seed(case['seed']);pairs=[]
 def choose(z):return int(z.argmax(-1)) if policy=='greedy' else int(torch.multinomial(z.softmax(-1)[0],1,generator=rng))
 with torch.inference_mode():
  for _ in range(steps):
   f={k:x[None] for k,x in arrays(h,model.window).items()};encoded=model.encode(**f);p=choose(model.pitch_logits(encoded,torch.tensor([h[-1]['pitch']])));c=encoded+model.next_pitch(torch.tensor([p]));d=choose(model.duration(c.tanh()));w=choose(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()));dur=vocab['duration_quarters'][d];wait=vocab['wait_quarters'][w];z=dict(on=dict(inst=1,pitch=p,vel=h[-1]['velocity'],time=float(Q(wait))*.75),off=dict(inst=1,pitch=p,vel=0,time=float(Q(dur))*.75));pairs.append(z);h.append(dict(pitch=p,velocity=h[-1]['velocity'],duration_quarters=dur,wait_quarters=wait))
 return dict(name=case['name'],suite=case['suite'],mode=policy,pairs=pairs,flags=flags([x['on']['pitch'] for x in pairs]))

def recurrence(rows,cases,window):
 cycles=[]
 for row in rows:
  h=history(cases[row['name']]);seen={}
  for step,z in enumerate(row['pairs']):
   f={k:x[None] for k,x in arrays(h,window).items()};digest=feature_hash(f,0)
   if digest in seen:
    first=seen[digest];assert z==row['pairs'][first];cycles.append(dict(case=row['name'],first=first,again=step,period=step-first));break
   seen[digest]=step;append(h,z)
 return cycles

def extended128(model,vocab,cases,path):
 model.eval();torch.set_num_threads(1);rows=[base.p.e.attach(generate(model,c,vocab,'greedy',128),c) for c in cases];path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));loops=recurrence(rows,{c['name']:c for c in cases},model.window);return dict(archive=path.name,sha256=base.sha(path),cases=len(rows),notes_each=128,max_generated_same=max(max(len(list(g)) for _,g in __import__('itertools').groupby([x['on']['pitch'] for x in r['pairs']])) for r in rows),Same8=sum(r['flags']['same8'] for r in rows),AB8=sum(r['flags']['alternating8'] for r in rows),exact_input_cycle_cases=len(loops),cycles=loops)
