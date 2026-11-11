#!/usr/bin/env python3
"""All fixed joint/frozen models: source-fed versus own full generated contexts."""
import argparse,gzip,hashlib,importlib.util,json,struct,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.residual_prefix_memory import ResidualPrefixModel
from training.register_written_attack import batch
from training.relative_written_attack import masked_heads
from training.causal_trace_contexts import causal_contexts
from training.observed_input_aliases import input_bytes
from training.source_motion_categories import observed_motion,motion_category
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def fullkey(view,anchor):return sha(input_bytes(view)+struct.pack('<i',anchor))
def categories(prob,direction):
 if not direction:return {}
 delta=torch.arange(255)-127
 return {k:float(prob[mask].sum()) for k,mask in dict(same_pitch=delta==0,opposite_direction=delta*direction<0,same_direction_step=((delta*direction==1)|(delta*direction==2)),same_direction_larger_interval=delta*direction>2).items()}

def detail(z,anchor,motion):
 classes=torch.arange(255);valid=(anchor+classes-127>=0)&(anchor+classes-127<=127)
 z=z.masked_fill(~valid,-torch.inf);p=z.softmax(-1);mode=int(z.argmax());other=z.clone();other[127]=-torch.inf;nonrepeat=int(other.argmax());top=z.topk(2)
 return dict(mode_delta=mode-127,repeat_probability=float(p[127]),mode_probability=float(p[mode]),top2_logit_margin=float(top.values[0]-top.values[1]),best_nonrepeat_delta=nonrepeat-127,best_nonrepeat_probability=float(p[nonrepeat]),direction_mass=categories(p,motion['direction']),equal_mass=dict(repeat=float(p[127]),exit=float(1-p[127])))

def firstrun(events,direction=False):
 pitches=[e['pitch'] for e in events];run=1;sign=None
 for i in range(1,len(pitches)):
  d=pitches[i]-pitches[i-1]
  if not direction:run=run+1 if d==0 else 1
  elif abs(d) in (1,2):
   current=1 if d>0 else -1;run=run+1 if current==sign else 2;sign=current
  else:run=1;sign=None
  if run>=24:return dict(start_step=i-22,confirmed_step=i+1,pitch=pitches[i],direction=sign if direction else 0)
 return None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 data=mod('data134','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup()
 fresh=mod('fresh134','scripts/evaluate-future-attacks-v113.py');fr,roster,fv,ft,fs=fresh.prepare()
 rf=ROOT/'training/reports/frozen-prefix-v133-training.json';jf=ROOT/'training/reports/prefix-memory-v131-training.json';r=json.loads(rf.read_text());j=json.loads(jf.read_text());assert r['complete'] and j['complete']
 assert hashes==r['protocol']['source_hashes']==j['protocol']['source_hashes']
 cohorts=dict(old=old,horn=horn,complete=new,purcell=vocals);trainids=old+horn+new+vocals;assert len(trainids)==len(set(trainids))==22101
 # Exact complete inputs, unlike motion suffix matches, include all9channels and window length/anchor.
 support=defaultdict(list)
 for i in trainids:support[fullkey(views[i],rows[i]['observed'][-1]['pitch'])].append(i)
 chains=[]
 for a in roster:
  chain=sorted((row['source_target_event_index'],i) for i,row in enumerate(fr) if row['source_line']==a['line'] and row['source_target_event_index']>=a['source_target_event_index']);assert len(chain)>=32;chains.append([i for _,i in chain[:32]])
 arms=[]
 for seed in (17,29):
  for variant,parent in [('joint',next(a for a in j['results'] if a['seed']==seed and a['variant']=='history')),('frozen',next(a for a in r['results'] if a['seed']==seed))]:arms.append(dict(seed=seed,variant=variant,point=parent['curve'][-1]))
 protocol=dict(experiment='v134 all fixed joint/frozen source-feed and residual histories audit',source_hashes=hashes,training_reports={str(rf.relative_to(ROOT)):sha(rf.read_bytes()),str(jf.relative_to(ROOT)):sha(jf.read_bytes())},seeds=[17,29],variants=['joint','frozen'],source_positions=22101,reused_reserved_positions=len(fr),native_attacks=96,cases_per_model=30,source_reference_attacks=32,source_summary_thresholds=dict(equal=[2,3,4,8,16],direction=[2,4,8,16]),scope='Read only all four fixed512models. Actual source labels only on actual source-fed histories. No source-future targets attached to generated contexts; alignment comparisons are descriptions of divergence, not correctness labels. Full9channel float32 window equality is distinct from partial suffix matching. No new reserved sources, optimizer updates, inference correction or promotion.',installed=False)
 source_summary=mod('summary134','scripts/audit-learned-motion-v123.py').summarize
 outputs=[];source_count=generated_count=0
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 with torch.inference_mode():
  for arm in arms:
   point=arm['point'];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];model=ResidualPrefixModel(len(nd),len(nw),'history');model.load_state_dict(load_file(str(path)));model.eval();fed={};reserved={}
   for rs,vs,ids,destination in [(rows,views,trainids,fed),(fr,fv,list(range(len(fr))),reserved)]:
    for start in range(0,len(ids),128):
     ix=ids[start:start+128];x,n,y,anchors=batch(rs,ix,vs,dv,wv);z=masked_heads(model,x,n,anchors,'relative')[0]
     for k,i in enumerate(ix):
      motion=observed_motion(rs[i]['observed']);destination[i]=dict(record_index=i,work=rs[i]['canonical_work'],line=rs[i]['source_line'],source_target_event_index=rs[i]['source_target_event_index'],motion=motion,target_delta=int(y[k,0])-127,**detail(z[k],int(anchors[k]),motion));source_count+=1
   cases=[]
   for k,a in enumerate(roster):
    events=point['cases96'][k]['events'];assert len(events)==96;ri=a['record_index'];native=[]
    contexts=list(causal_contexts(fr[ri],ft[ri],fs[ri],events));assert len(contexts)==96
    for step,((view,context),event) in enumerate(zip(contexts,events),1):
     x=torch.tensor([view]);n=torch.tensor([len(view)]);raw=model(x,n);anchor=context[-1]['pitch'];motion=observed_motion(context);d=detail(raw[0][0],anchor,motion)
     assert anchor+d['mode_delta']==event['pitch'];role,duration,wait=[int(z[0].argmax()) for z in raw[1:]]
     assert ('grace' if role else 'note')==event['role'] and nd[duration]==event['written_duration_quarters'] and nw[wait]==event['wait_quarters']
     key=fullkey(view,anchor);matches=support.get(key,[])
     native.append(dict(step=step,input_sha256=key,observed_motion=motion,exact_train_matches=matches,**d));generated_count+=1
    truths=[dict(fr[i]['target'],wait_quarters=str(sum((Fraction(t['written_duration_quarters']) for t in fr[i]['target_intervening_timing']),Fraction(0)))) for i in chains[k]]
    first_pitch=next((i+1 for i,(e,t) in enumerate(zip(events,truths)) if e['pitch']!=t['pitch']),None)
    first_rhythm=next((i+1 for i,(e,t) in enumerate(zip(events,truths)) if any(e[q]!=t[q] for q in ('role','written_duration_quarters','wait_quarters'))),None)
    same=firstrun(events);direction=firstrun(events,True);dg=diagnose(events)
    assert (same is not None)==(dg['longest_same_pitch_run']>=24) and (direction is not None)==(dg['longest_stepwise_same_direction_notes']>=24)
    cases.append(dict(roster_index=k,work=a['work'],same24=same,directional24=direction,first_source_pitch_mismatch_within32=first_pitch,first_source_rhythm_mismatch_within32=first_rhythm,steps=native,source_fed32=[reserved[i] for i in chains[k]]))
   summaries={name:source_summary(fed,ids,[2,4,8,16],[2,3,4,8,16]) for name,ids in cohorts.items()}
   summaries['reused_reserved']=source_summary(reserved,list(range(len(fr))),[2,4,8,16],[2,3,4,8,16])
   outputs.append(dict(seed=arm['seed'],variant=arm['variant'],weight_path=point['weight_path'],weight_sha256=point['weight_sha256'],source_summaries=summaries,source_details=list(fed.values()),reserved_source_details=list(reserved.values()),cases=cases));print('AUDITED',arm['seed'],arm['variant'],'same24',sum(c['same24'] is not None for c in cases),'directional24',sum(c['directional24'] is not None for c in cases),flush=True)
 report=dict(protocol=protocol,results=outputs,source_conditionals=source_count,native_conditionals=generated_count,optimizer_updates=0,installed=False)
 raw=json.dumps(report,sort_keys=True,separators=(',',':')).encode();archive=ROOT/'training/research-archives/frozen-residuals-v134/traces.json.gz'
 compact=dict(protocol=protocol,results=[{k:v for k,v in a.items() if k not in ('source_details','reserved_source_details','cases')} for a in outputs],archive_path=str(archive.relative_to(ROOT)),uncompressed_sha256=sha(raw),source_conditionals=source_count,native_conditionals=generated_count,optimizer_updates=0,installed=False)
 out=ROOT/'training/reports/frozen-residuals-v134.json'
 if args.verify:
  assert gzip.decompress(archive.read_bytes())==raw and json.loads(out.read_text())==compact
  print('ALL RECORDS EXACT SECOND-PROCESS REPLAY',source_count,generated_count,flush=True)
 else:
  assert not archive.exists() and not out.exists();archive.parent.mkdir(exist_ok=False);archive.write_bytes(gzip.compress(raw,mtime=0));out.write_text(json.dumps(compact,indent=2)+'\n')
if __name__=='__main__':main()
