#!/usr/bin/env python3
"""Matched targets and models; only the validated past-history representation changes."""
import hashlib,importlib.util,json,math,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.indexed_note_data import IndexedNotes,STYLES
from training.native_note_records import batch
from training.native_history_experiment import NativeIndex,View,rollout
from training.capacity_note_model import CapacityNoteModel
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-expanded-repertoire.py'));h=importlib.util.module_from_spec(s);s.loader.exec_module(h)

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/restored-history-v52';out.mkdir(exist_ok=False);parent=ROOT/'training/data/repertoire-cleared-personal-v45';newroot=ROOT/'training/data/native-history-personal-v51';oldroot=ROOT/'training/data/source-integrity-personal-v29';pm=json.loads((parent/'manifest.json').read_text());nm=json.loads((newroot/'manifest.json').read_text());om=json.loads((oldroot/'manifest.json').read_text());keys=[json.loads((ROOT/f'training/reports/{n}').read_text()) for n in ('listening-validation-v40-key.json','pitch-preference-v43-key.json')];exclude={c['composition'] for k in keys for c in k['cases']}
 old=IndexedNotes(oldroot/'train.jsonl',om['files']['train.jsonl'],exclude);short=IndexedNotes(parent/'train.jsonl',pm['files']['train.jsonl']);long=NativeIndex(newroot/'train.jsonl',nm['splits']['train']['sha256']);sv=IndexedNotes(parent/'validation.jsonl',pm['files']['validation.jsonl']);lv=NativeIndex(newroot/'validation.jsonl',nm['splits']['validation']['sha256']);ov=IndexedNotes(oldroot/'validation.jsonl',om['files']['validation.jsonl']);assert len(short)==len(long) and len(sv)==len(lv)
 assert all(a[0:2]==b[0:2] and a[3:]==b[3:] for a,b in zip(short.meta,long.meta));assert all(a[0:2]==b[0:2] and a[3:]==b[3:] for a,b in zip(sv.meta,lv.meta))
 selected=[]
 for style in STYLES:
  candidates=[i for i,m in enumerate(sv.meta) if m[0]==style];selected.extend(sorted(candidates,key=lambda i:hashlib.sha256((sv.meta[i][1]+':'+str(sv.row(i)['source_target_start'])).encode()).hexdigest())[:256])
 assert len(selected)==768;fixed=[]
 for style in STYLES:
  eligible={}
  for i,(a,b) in enumerate(zip(sv.meta,lv.meta)):
   if a[0]==style and b[2]>=32 and b[2]>a[2]:eligible.setdefault(a[1],i)
  chosen=sorted(eligible,key=lambda g:hashlib.sha256(('v52:'+g).encode()).hexdigest())[:6];assert len(chosen)==6
  fixed.extend(dict(composition=g,index=eligible[g],style=style) for g in chosen)
 (out/'frozen-evaluation.json').write_text(json.dumps(dict(source_validation_indices=selected,extended_rollouts=fixed),indent=2)+'\n');assert h.sha(parent/'test.jsonl')==pm['files']['test.jsonl'];results=[];protocol=h.sha(ROOT/'training/RESTORED-HISTORY-PERSONAL-V52.md')
 for seed in (42,43,44):
  cp=ROOT/f'training/runs/expanded-repertoire-v46/{seed}-expanded.pt';state=torch.load(cp,weights_only=True)
  for arm in ('control','restored'):
   torch.manual_seed(seed);m=CapacityNoteModel(160);m.load_state_dict(state['model'],strict=True);opt=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=.01);rng=random.Random(seed+152000);target_digest=hashlib.sha256();start=time.perf_counter();logs=[];extended=0
   for step in range(128):
    rows=[]
    for style in STYLES:
     oi=old.sample(style,16,rng);ni=short.sample(style,16,rng);rows.extend(old.row(i) for i in oi);rows.extend((short if arm=='control' else long).row(i) for i in ni);target_digest.update(json.dumps([oi,ni]).encode());extended+=sum(long.meta[i][2]>short.meta[i][2] for i in ni)
    x,y=batch(rows);m.train();z=m(x);loss=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1));lr=1e-5*(.2+.8*.5*(1+math.cos(math.pi*step/127)))
    for g in opt.param_groups:g['lr']=lr
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%64==0:
     entry=dict(step=step+1,loss=float(loss.detach()),seconds=time.perf_counter()-start);logs.append(entry);print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
   path=out/f'{seed}-{arm}.pt';torch.save(dict(model=m.state_dict(),width=160,seed=seed,arm=arm,updates=128,initial_sha256=h.sha(cp),protocol_sha256=protocol),path);m.eval();result=dict(seed=seed,arm=arm,updates=128,checkpoint_sha256=h.sha(path),initial_sha256=h.sha(cp),sampled_target_digest=target_digest.hexdigest(),selected_new_rows_with_extension=extended,old_validation=h.evaluate(m,ov),new_validation_legacy=h.evaluate(m,View(sv,selected)),new_validation_restored=h.evaluate(m,View(lv,selected)),raw_legacy=[dict(**p,result=rollout(m,sv.row(p['index']))) for p in fixed],raw_restored=[dict(**p,result=rollout(m,lv.row(p['index']))) for p in fixed],logs=logs)
   results.append(result);(out/'partial-evaluation.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(dict(stage='arm_complete',seed=seed,arm=arm)),flush=True)
 for seed in (42,43,44):
  pair=[a for a in results if a['seed']==seed];assert pair[0]['sampled_target_digest']==pair[1]['sampled_target_digest']
 report=dict(results=results,optimizer_updates=768,protocol_sha256=protocol,frozen_source_validation_targets=768,extended_rollout_contexts=18,same_target_sampling_verified=True,new_test_sealed=True,installed_in_desktop=False,music_quality_verified=False)
 (ROOT/'training/reports/restored-history-v52-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
