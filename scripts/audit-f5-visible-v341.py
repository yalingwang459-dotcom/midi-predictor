"""Unlabelled user-failure regression, generated-only AND prefix-visible counts."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-solo-expansion-v340.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.wide_note_model_v336 import WideNoteModel
from training.macro_note_model_v324 import note_arrays

def cases():
 out=[]
 for n in (1,2,4,8,12,24):
  events=[e for _ in range(n) for e in (dict(inst=1,pitch=77,vel=80,time=0.),dict(inst=1,pitch=77,vel=0,time=.75))]
  for seed in (17,29):out.append(dict(name=f'F5-prefix{n}-stream{seed}',suite='user_F5',seed=seed,events=events))
 return out

def freeze():
 p=dict(date='2026-11-26',purpose='Frozen unlabelled user F5 regression before querying v340candidates. Not fresh musical source or gold next-pitch supervision. Includes entire supplied prefix and generated notes; no synthetic target or output repair.',
  cases=cases(),greedy_case_names=[x['name'] for x in cases() if x['seed']==17],model_arms=['control','expanded'],model_seeds=[17,29],baseline='Shared initial expanded-vocabulary weights per model seed, once.',
  source_implementation_sha256=t.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py'),implementation_sha256=t.c.t.b.t.role.sha(Path(__file__)),optimizer_updates=0,installed=False)
 t.c.t.b.t.role.freeze(t.R/'F5-visible-v341-protocol.json',p);return p

def main():
 p=freeze();vocab=json.loads((t.DATA/'train-vocabulary.json').read_text());index=json.loads((t.R/'solo-expansion-v340-training.json').read_text());results=[];traces={};count=0;torch.set_num_threads(1)
 for item in index['results']:
  r=json.loads((t.R/item['report']).read_text());archive=t.A/r['archive'];assert t.c.t.b.t.role.sha(archive)==r['archive_sha256']
  phases=['final']+(['initial'] if r['arm']=='control' else [])
  with tarfile.open(archive) as tar:states={'final':load(tar.extractfile('model.safetensors').read()),'initial':load(tar.extractfile('initial.safetensors').read())}
  for phase in phases:
   model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);model.load_state_dict(states[phase],strict=True);model.eval();label=f"{r['label']}-{phase}";output={}
   for policy in ('sample','greedy'):
    cc=p['cases'] if policy=='sample' else [x for x in p['cases'] if x['name'] in p['greedy_case_names']]
    output[policy]=[t.attach(t.c.t.b.t.generate(model,case,vocab,policy),case) for case in cc];count+=len(cc)*24
   traces[label]=output
   results.append(dict(label=label,model_archive_sha256=r['archive_sha256'],summaries={policy:dict(n=len(rows),generated_same8=sum(x['flags']['same8'] for x in rows),visible_same8=sum(x['visible']['same8_touching_generated'] for x in rows),visible_same24=sum(x['visible']['same24_touching_generated'] for x in rows),max_visible_same=max(x['visible']['longest_same_run_touching_generated'] for x in rows)) for policy,rows in output.items()}))
 # Explicit last16 horizon alias: 16 and24 identical-pitch/rhythm histories are indistinguishable.
 def history(n):return [dict(pitch=77,velocity=80,duration_quarters='1',wait_quarters='0') for _ in range(n)]
 a,b=note_arrays(history(16)),note_arrays(history(24));assert all(torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y for x,y in zip(a,b))
 path=t.A/'F5-visible-v341-traces.json.gz';path.write_bytes(gzip.compress(json.dumps(traces,separators=(',',':')).encode(),mtime=0));assert count==2592
 t.c.t.b.t.role.write(t.R/'F5-visible-v341-audit.json',dict(complete=True,optimizer_updates=0,pairs=count,trace_sha256=t.c.t.b.t.role.sha(path),results=results,last16_alias_for_prefix16_and24_verified=True,
  scope='Alias is a representation limitation, not proof of sole cause. Timing feedback can change histories. No successor labels were invented and no model/notes altered. Prefix24alreadycontains24same notes; visible flags measure runs touching at least one generated note, not prefix-only runs.',installed=False))
 print('AUDITED',count,results,flush=True)

if __name__=='__main__':
 if '--freeze' in sys.argv:freeze()
 else:main()
