"""Joint repeat/change interpretation: high repeat recall alone is insufficient."""
import importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-preserve-before-adapt-v343.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
from training.relative_note_model_v329 import logits

def freeze():
 p=dict(date='2026-11-27',purpose='Additional descriptive repeat/change confusion audit. Frozen after v343training began, before this candidate-cohort audit; not a replacement preregistered gate. High legitimate-repeat recall can be trivial if exits also stay same.',
  input_protocol_sha256=s.t.e.c.t.b.t.role.sha(s.R/'preserve-before-adapt-v343-protocol.json'),implementation_sha256=s.t.e.c.t.b.t.role.sha(Path(__file__)),
  cohorts='L16 repeat_continue vs repeat_exit, separately for oldTRAIN/oldDEV/newTRAIN/newDEV/soloTRAIN. All true labels are source next-note equality, not model-generated gold. Report TP/FN/FP/TN and exact exit pitch separately; missing class means no balanced-accuracy/F1 claim.',optimizer_updates=0,installed=False)
 s.t.e.c.t.b.t.role.freeze(s.R/'repeat-decisions-v344-protocol.json',p);return p

def classify(model,records,tensors,domain,split):
 ids=[i for i,r in enumerate(records) if r['metadata']['domain']==domain and r['metadata']['split']==split and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind'] in ('repeat_continue','repeat_exit')]
 if not ids:return dict(n=0,scope='No examples; no performance conclusion')
 tp=fn=fp=tn=exact_exit=0;model.eval();torch.set_num_threads(4)
 with torch.inference_mode():
  for start in range(0,len(ids),256):
   batch=ids[start:start+256];p=logits(model,tensors,batch)[1].argmax(-1);last=tensors['pitch'][batch,tensors['lengths'][batch]-1];y=tensors['y'][batch,0];positive=y==last;pred=p==last
   tp+=int((positive&pred).sum());fn+=int((positive&~pred).sum());fp+=int((~positive&pred).sum());tn+=int((~positive&~pred).sum());exact_exit+=int(((p==y)&~positive).sum())
 repeat_n=tp+fn;exit_n=fp+tn;both=repeat_n>0 and exit_n>0
 return dict(n=len(ids),true_repeats=repeat_n,true_exits=exit_n,TP=tp,FN=fn,FP=fp,TN=tn,exact_exit_pitch_correct=exact_exit,
  repeat_recall=tp/repeat_n if repeat_n else None,exit_change_recall=tn/exit_n if exit_n else None,
  repeat_precision=tp/(tp+fp) if tp+fp else None,balanced_accuracy=.5*(tp/repeat_n+tn/exit_n) if both else None,
  repeat_F1=2*tp/(2*tp+fp+fn) if both and 2*tp+fp+fn else None,scope='Repeat/change diagnostic; an arbitrary different pitch is not automatically musical.')

def main():
 freeze();records,vocab,tensors,old_count,positions,lookup=s.t.e.setup();index=json.loads((s.R/'preserve-before-adapt-v343-training.json').read_text());results=[];initial_seen=set()
 for item in index['results']:
  r=json.loads((s.R/item['report']).read_text());archive=s.A/r['archive'];assert s.t.e.c.t.b.t.role.sha(archive)==r['archive_sha256']
  phases=['final']+(['initial'] if r['seed'] not in initial_seen else []);initial_seen.add(r['seed'])
  with tarfile.open(archive) as tar:
   for phase in phases:
    model=s.t.make(vocab,load(tar.extractfile('initial.safetensors' if phase=='initial' else 'model.safetensors').read()))
    cohort={d+'/'+split:classify(model,records,tensors,d,split) for d,split in [('old','train'),('old','development'),('new','train'),('new','development'),('solo','train')]}
    results.append(dict(label=r['label'],phase=phase,archive_sha256=r['archive_sha256'],cohorts=cohort));print(r['label'],phase,cohort['old/development'],flush=True)
 s.t.e.c.t.b.t.role.write(s.R/'repeat-decisions-v344-audit.json',dict(complete=True,optimizer_updates=0,results=results,installed=False,musicality_verified=False))
if __name__=='__main__':
 if '--freeze' in sys.argv:freeze()
 else:main()
