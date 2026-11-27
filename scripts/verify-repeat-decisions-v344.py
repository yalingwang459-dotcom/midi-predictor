"""Independent scalar confusion accounting from live predictions in different batches."""
import importlib.util,json,tarfile
import torch
from safetensors.torch import load
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-repeat-decisions-v344.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
from training.relative_note_model_v329 import logits
records,vocab,tensors,*_=a.s.t.e.setup();report=json.loads((a.s.R/'repeat-decisions-v344-audit.json').read_text());protocol=json.loads((a.s.R/'repeat-decisions-v344-protocol.json').read_text())
assert protocol['implementation_sha256']==a.s.t.e.c.t.b.t.role.sha(ROOT/'scripts/audit-repeat-decisions-v344.py')
checked=0;torch.set_num_threads(4)
for row in report['results']:
 r=json.loads((a.s.R/('preserve-before-adapt-v343-'+row['label']+'.json')).read_text());path=a.s.A/r['archive'];assert a.s.t.e.c.t.b.t.role.sha(path)==row['archive_sha256']
 with tarfile.open(path) as tf: model=a.s.t.make(vocab,load(tf.extractfile('initial.safetensors' if row['phase']=='initial' else 'model.safetensors').read()))
 model.eval()
 for scope,c in row['cohorts'].items():
  domain,split=scope.split('/');ids=[i for i,x in enumerate(records) if x['metadata']['domain']==domain and x['metadata']['split']==split and x['metadata']['requested_length']==16 and x['metadata']['source_fullhistory_kind'] in ('repeat_exit','repeat_continue')];counts=[0,0,0,0];exact=0
  with torch.inference_mode():
   for start in range(0,len(ids),97):
    batch=ids[start:start+97];pred=logits(model,tensors,batch)[1].argmax(-1).tolist()
    for i,p in zip(batch,pred):
     last=int(tensors['pitch'][i,int(tensors['lengths'][i])-1]);y=int(tensors['y'][i,0]);actual=y==last;same=p==last
     counts[0 if actual and same else 1 if actual else 2 if same else 3]+=1;exact+=int(not actual and p==y);checked+=1
  assert counts==[c[k] for k in ('TP','FN','FP','TN')] and exact==c['exact_exit_pitch_correct'] and sum(counts)==c['n']
  tp,fn,fp,tn=counts;assert c['true_repeats']==tp+fn and c['true_exits']==fp+tn
  if tp+fn and fp+tn:assert c['balanced_accuracy']==.5*(tp/(tp+fn)+tn/(fp+tn))
 print('VERIFIED',row['label'],row['phase'],flush=True)
a.s.t.e.c.t.b.t.role.write(a.s.R/'repeat-decisions-v344-verification.json',dict(complete=True,models=6,all_source_repeat_decisions_recomputed=checked,different_batch_size=97,optimizer_updates=0,installed=False,musicality_verified=False))
