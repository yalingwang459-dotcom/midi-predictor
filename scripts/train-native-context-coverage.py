#!/usr/bin/env python3
"""Matched real-context coverage pilot; source CE only, no inference correction."""
import copy,hashlib,importlib.util,json,math,random,sys,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.indexed_note_data import IndexedNotes,STYLES
from training.native_context_sampling import pools,sample,bucket
from training.temporal_note_model import dataset
from training.capacity_note_model import CapacityNoteModel
ROOT=Path(__file__).resolve().parent.parent

def helper(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
h=helper('train-expanded-repertoire.py');diagnostic=helper('audit-repeat-probability.py')

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/native-context-v48';out.mkdir(exist_ok=False)
 oldroot=ROOT/'training/data/source-integrity-personal-v29';newroot=ROOT/'training/data/repertoire-cleared-personal-v45';om=json.loads((oldroot/'manifest.json').read_text());nm=json.loads((newroot/'manifest.json').read_text())
 keys=[json.loads((ROOT/f'training/reports/{name}').read_text()) for name in ('listening-validation-v40-key.json','pitch-preference-v43-key.json')];exclude={c['composition'] for k in keys for c in k['cases']}
 old=IndexedNotes(oldroot/'train.jsonl',om['files']['train.jsonl'],exclude);new=IndexedNotes(newroot/'train.jsonl',nm['files']['train.jsonl']);ov=IndexedNotes(oldroot/'validation.jsonl',om['files']['validation.jsonl']);nv=IndexedNotes(newroot/'validation.jsonl',nm['files']['validation.jsonl']);op,np=pools(old),pools(new);fixed=json.loads((ROOT/'training/runs/expanded-repertoire-v46/frozen-prompts.json').read_text());assert h.sha(newroot/'test.jsonl')==nm['files']['test.jsonl'];one=[i for i,meta in enumerate(nv.meta) if meta[2]==1];results=[];protocol=h.sha(ROOT/'training/NATIVE-CONTEXT-COVERAGE-PERSONAL-V48.md')
 for seed in (42,43,44):
  cp=ROOT/f'training/runs/expanded-repertoire-v46/{seed}-expanded.pt';state=torch.load(cp,weights_only=True)
  for arm in ('control','native_context'):
   torch.manual_seed(seed);m=CapacityNoteModel(160);m.load_state_dict(state['model'],strict=True);opt=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=.01);rng=random.Random(seed+148000);counts=Counter();logs=[];start=time.perf_counter()
   for step in range(128):
    rows=[]
    for style in STYLES:
     for name,index,pool in [('old',old,op),('new',new,np)]:
      ids=index.sample(style,16,rng) if arm=='control' else sample(pool,style,16,rng)
      for i in ids:counts[name+':'+bucket(index.meta[i][2])]+=1;rows.append(index.row(i))
    x,y,*_=dataset(rows,64);m.train();z=m(x);loss=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1));lr=1e-5*(.2+.8*.5*(1+math.cos(math.pi*step/127)))
    for group in opt.param_groups:group['lr']=lr
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%64==0:
     entry=dict(step=step+1,loss=float(loss.detach()),seconds=time.perf_counter()-start);logs.append(entry);print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
   path=out/f'{seed}-{arm}.pt';torch.save(dict(model=m.state_dict(),seed=seed,arm=arm,width=160,updates=128,initial_sha256=h.sha(cp),protocol_sha256=protocol),path);m.eval()
   result=dict(seed=seed,arm=arm,updates=128,checkpoint_sha256=h.sha(path),initial_sha256=h.sha(cp),source_sample_counts=dict(counts),old_validation=h.evaluate(m,ov),new_validation=h.evaluate(m,nv),observed_one_note_context=diagnostic.observed(m,nv,one),new_raw=[dict(**p,result=h.rollout(m,nv.row(p['index']))) for p in fixed],logs=logs)
   results.append(result);(out/'partial-evaluation.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(dict(stage='arm_complete',seed=seed,arm=arm,one_note_repeat_top1=result['observed_one_note_context']['top1_repeat_rate'])),flush=True)
 report=dict(protocol_sha256=protocol,results=results,optimizer_updates=768,new_test_sealed=True,installed_in_desktop=False,music_quality_verified=False)
 (ROOT/'training/reports/native-context-v48-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
