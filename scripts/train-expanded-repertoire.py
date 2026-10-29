#!/usr/bin/env python3
"""Fixed paired breadth experiment; bounded input decoding, no runtime changes."""
import copy,hashlib,importlib.util,json,math,random,statistics,sys,time
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.indexed_note_data import IndexedNotes,STYLES
from training.capacity_note_model import CapacityNoteModel
from training.trajectory_diagnostics import trajectory_pattern_summary
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('roll',Path(__file__).with_name('merge-fresh-note-models.py'));roll=importlib.util.module_from_spec(spec);spec.loader.exec_module(roll)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()

@torch.inference_mode()
def evaluate(m,index):
 m.eval();stats=defaultdict(lambda:[0.,0,0,0]);groups=defaultdict(lambda:[0.,0,0]);start=time.perf_counter()
 for offset in range(0,len(index),128):
  ids=list(range(offset,min(offset+128,len(index))));x,y,*_=index.batch(ids);z=m(x);loss=F.cross_entropy(z[0],y[:,0],reduction='none');hit=z[0].argmax(-1)==y[:,0];repeat=z[0].argmax(-1)==127
  for j,i in enumerate(ids):
   style,group,n,domain,_=index.meta[i];bucket='1' if n==1 else '2-4' if n<=4 else '5-16' if n<=16 else '17-64'
   for key in ('all','style:'+style,'domain:'+domain,'context:'+bucket):
    a=stats[key];a[0]+=float(loss[j]);a[1]+=int(hit[j]);a[2]+=1;a[3]+=int(repeat[j])
   a=groups[(style,group)];a[0]+=float(loss[j]);a[1]+=int(hit[j]);a[2]+=1
 result={k:dict(pitch_nll=a[0]/a[2],pitch_accuracy=a[1]/a[2],examples=a[2],top1_same_as_last_rate=a[3]/a[2]) for k,a in stats.items()}
 result['macro_style_pitch_nll']=statistics.mean(result['style:'+s]['pitch_nll'] for s in STYLES);result['macro_style_pitch_accuracy']=statistics.mean(result['style:'+s]['pitch_accuracy'] for s in STYLES)
 result['macro_style_composition_accuracy']=statistics.mean(statistics.mean(a[1]/a[2] for (style,g),a in groups.items() if style==s) for s in STYLES);result['seconds']=time.perf_counter()-start
 return result

def prompts(index):
 chosen=[]
 for style in STYLES:
  eligible={}
  for i,(s,g,n,_,_) in enumerate(index.meta):
   if s==style and n>=20:eligible.setdefault(g,i)
  for g in sorted(eligible,key=lambda g:hashlib.sha256(('v46:'+g).encode()).hexdigest())[:10]:chosen.append(dict(index=eligible[g],composition=g,style=style))
 assert len(chosen)==30
 return chosen

def rollout(m,row):
 r=roll.raw_rollout(m,row);events=r['generated_events'];labels=[]
 for i,n in enumerate(events):labels.append([n[2]-events[i-1][2]+127 if i else 127,max(0,n[0]-events[i-1][0]-events[i-1][3]) if i else 0,n[3],n[4]//8])
 # Raw event arrays stay in ignored run reports; tracked reports retain summaries.
 return dict(pattern=trajectory_pattern_summary(labels),pitches=[n[2] for n in events],gaps=[v[1] for v in labels],durations=[n[3] for n in events])

def main():
 torch.set_num_threads(1);root=ROOT/'training/runs/expanded-repertoire-v46';root.mkdir(exist_ok=False)
 oldroot=ROOT/'training/data/source-integrity-personal-v29';newroot=ROOT/'training/data/repertoire-cleared-personal-v45';oldm=json.loads((oldroot/'manifest.json').read_text());newm=json.loads((newroot/'manifest.json').read_text())
 oldkey=json.loads((ROOT/'training/reports/listening-validation-v40-key.json').read_text());pitchkey=json.loads((ROOT/'training/reports/pitch-preference-v43-key.json').read_text());excluded={c['composition'] for c in oldkey['cases']}|{c['composition'] for c in pitchkey['cases']}
 old=IndexedNotes(oldroot/'train.jsonl',oldm['files']['train.jsonl'],excluded);new=IndexedNotes(newroot/'train.jsonl',newm['files']['train.jsonl']);oldval=IndexedNotes(oldroot/'validation.jsonl',oldm['files']['validation.jsonl']);newval=IndexedNotes(newroot/'validation.jsonl',newm['files']['validation.jsonl'])
 assert sha(newroot/'test.jsonl')==newm['files']['test.jsonl']
 oldgroups=set(g for s in STYLES for g in old.groups[s]);newgroups=set(g for s in STYLES for g in new.groups[s]);valgroups={r[1] for r in newval.meta};testgroups={w['composition_id'] for w in newm['works'] if w['split']=='test'}
 assert not oldgroups&newgroups and not newgroups&valgroups and not newgroups&testgroups and not valgroups&testgroups
 cp=ROOT/'training/runs/capacity-note-personal-v39/seed-42/width160.pt';state=torch.load(cp,weights_only=True);base=CapacityNoteModel(160);base.load_state_dict(state['model'],strict=True);base.eval();fixed=prompts(newval)
 (root/'frozen-prompts.json').write_text(json.dumps(fixed,indent=2)+'\n');protocol_hash=sha(ROOT/'training/REPERTOIRE-TRAINING-PERSONAL-V46.md');results=[]
 print(json.dumps(dict(stage='indexed',old_rows=len(old),new_rows=len(new),new_validation=len(newval),test_sealed=True)),flush=True)
 reference=dict(old_validation=evaluate(base,oldval),new_validation=evaluate(base,newval),new_raw=[dict(**p,result=rollout(base,newval.row(p['index']))) for p in fixed])
 # Recover reused v40 diagnostic contexts without materializing the entire old data.
 oldfull=IndexedNotes(oldroot/'train.jsonl',oldm['files']['train.jsonl']);oldprompts=[(c['id'],oldfull.row(c['train_row'])) for c in oldkey['cases']];oldfull.close()
 reference['old_raw']=[dict(case=i,result=rollout(base,r)) for i,r in oldprompts];(root/'reference.json').write_text(json.dumps(reference,indent=2)+'\n')
 for seed in (42,43,44):
  for arm in ('control','expanded'):
   torch.manual_seed(seed);m=copy.deepcopy(base);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);oldrng=random.Random(seed+146000);newrng=random.Random(seed+246000);logs=[];oldseen=set();newseen=set();started=time.perf_counter()
   for step in range(512):
    ids=[];origin=[]
    for style in STYLES:
     oi=old.sample(style,32,oldrng);ni=new.sample(style,16,newrng)
     ids.extend([old.row(i) for i in (oi if arm=='control' else oi[:16])]);origin.extend([0]*(32 if arm=='control' else 16));oldseen.update(oi if arm=='control' else oi[:16])
     if arm=='expanded':ids.extend(new.row(i) for i in ni);origin.extend([1]*16);newseen.update(ni)
    from training.temporal_note_model import dataset
    x,y,*_=dataset(ids,64);m.train();lr=1e-4*(.2+.8*.5*(1+math.cos(math.pi*step/511)))
    for g in opt.param_groups:g['lr']=lr
    z=m(x);loss=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%128==0:
     entry=dict(step=step+1,loss=float(loss.detach()),lr=lr,seconds=time.perf_counter()-started);logs.append(entry)
     torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),seed=seed,arm=arm,step=step+1,protocol_sha256=protocol_hash,initial_sha256=sha(cp)),root/f'{seed}-{arm}-progress.pt');print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
   torch.save(dict(model=m.state_dict(),width=160,seed=seed,arm=arm,updates=512,protocol_sha256=protocol_hash,initial_sha256=sha(cp)),root/f'{seed}-{arm}.pt')
   result=dict(seed=seed,arm=arm,updates=512,unique_old_rows=len(oldseen),unique_new_rows=len(newseen),unique_new_compositions=len({new.meta[i][1] for i in newseen}),new_compositions_by_style=dict(Counter(s for s in STYLES for g in {new.meta[i][1] for i in newseen if new.meta[i][0]==s})),old_validation=evaluate(m,oldval),new_validation=evaluate(m,newval),old_raw=[dict(case=i,result=rollout(m,r)) for i,r in oldprompts],new_raw=[dict(**p,result=rollout(m,newval.row(p['index']))) for p in fixed],logs=logs,seconds=time.perf_counter()-started)
   results.append(result);(root/'partial-evaluation.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(dict(stage='arm_complete',seed=seed,arm=arm,new_validation_nll=result['new_validation']['macro_style_pitch_nll'])),flush=True)
 report=dict(protocol_sha256=protocol_hash,old_data_sha256=sha(oldroot/'manifest.json'),new_data_sha256=sha(newroot/'manifest.json'),initial_sha256=sha(cp),reference=reference,results=results,total_optimizer_updates=3072,new_test_sealed=True,installed_in_desktop=False,music_quality_verified=False)
 (ROOT/'training/reports/expanded-repertoire-v46-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
