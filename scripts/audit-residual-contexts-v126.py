#!/usr/bin/env python3
"""All fixed v125 final trajectories: causal residual onset and TRAIN support."""
import gzip,hashlib,importlib.util,json,sys,struct
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel
from training.causal_trace_contexts import causal_contexts,suffix_key
from training.observed_input_aliases import input_bytes
from training.source_motion_categories import observed_motion

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def first_run(events):
 run=0;previous=None
 for i,e in enumerate(events):
  run=run+1 if e['pitch']==previous else 1;previous=e['pitch']
  if run==24:return dict(start_step=i-22,confirmed_step=i+1,pitch=previous)
 return None

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);setup=mod('setup126','scripts/train-complete-expansion-v121.py');rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes=setup.setup();ids=old+horn+new;pool={i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3};fresh=mod('fresh126','scripts/evaluate-future-attacks-v113.py');fr,roster,fv,ft,fs=fresh.prepare();training=ROOT/'training/reports/repeat-replay-v125-training.json';r=json.loads(training.read_text());assert r['complete'];models=[dict(seed=a['seed'],variant=a['variant'],**{k:a['curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in r['results']];p=dict(experiment='v126 all fixed-final residual onset and genuine TRAIN support',training_report_sha256=sha(training.read_bytes()),models=models,source_hashes=hashes,source_positions=len(ids),cases_per_model=30,native_attacks=96,source_fed_attacks=32,suffix_lengths=[4,8,16],projections=dict(full9='all9model features',clock8='adjacent/role/duration/clock, no register',motion3='adjacent/role/duration, no clock/register'),scope='All120native cases, allsteps and all3840source-fed decisions. Reused v112regression read only; no Boismortier outputs. Suffix matches are partial input component equality, NOT equivalent64event model inputs or inferred valid successor labels for generated music. No target donated, source retrieval or training.',optimizer_updates=0,installed=False);pf=ROOT/'training/reports/residual-contexts-v126-protocol.json';assert not pf.exists() or json.loads(pf.read_text())==p;pf.write_text(json.dumps(p,indent=2)+'\n');chains=[]
 for a in roster:
  chain=sorted((row['source_target_event_index'],i) for i,row in enumerate(fr) if row['source_line']==a['line'] and row['source_target_event_index']>=a['source_target_event_index']);assert len(chain)>=32;chains.append([i for _,i in chain[:32]])
 output=[];queries=set();query_full=set();conditional_count=0
 for arm,info in zip(r['results'],models):
  point=arm['curve'][-1];path=ROOT/info['weight_path'];assert sha(path.read_bytes())==info['weight_sha256'];model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(load_file(str(path)));model.eval();cases=[]
  with torch.no_grad():
   for k,a in enumerate(roster):
    events=point['cases96'][k]['events'];assert len(events)==96;ri=a['record_index'];native=[]
    for step,((view,context),event) in enumerate(zip(causal_contexts(fr[ri],ft[ri],fs[ri],events),events),1):
     anchor=context[-1]['pitch'];raw=model(torch.tensor([view]),torch.tensor([len(view)]));classes=torch.arange(255);z=raw[0][0].masked_fill((anchor+classes-127<0)|(anchor+classes-127>127),-1e9);mode=int(z.argmax())-127;assert anchor+mode==event['pitch'];role,dur,wait=[int(h[0].argmax()) for h in raw[1:]];assert ('grace' if role else 'note')==event['role'] and ds[dur]==event['written_duration_quarters'] and ws[wait]==event['wait_quarters'];prob=z.softmax(-1);nonrepeat=z.clone();nonrepeat[127]=-1e9;exitmode=int(nonrepeat.argmax());q={}
     for length in p['suffix_lengths']:
      for columns in [9,8,3]:
       key=suffix_key(view,length,columns)
       if key is not None:token=(length,columns,sha(key));queries.add(token);q[f'{length}:{columns}']=token[2]
     full=sha(input_bytes(view)+struct.pack('<i',anchor));query_full.add(full);native.append(dict(step=step,input_sha256=full,observed_motion=observed_motion(context),repeat_probability=float(prob[127]),best_nonrepeat_delta=exitmode-127,best_nonrepeat_probability=float(prob[exitmode]),mode_delta=mode,suffix_keys=q));conditional_count+=1
    source=[];truth=[]
    for j in chains[k]:
     row=fr[j];anchor=row['observed'][-1]['pitch'];z=model(torch.tensor([fv[j]]),torch.tensor([len(fv[j])]))[0][0];classes=torch.arange(255);z=z.masked_fill((anchor+classes-127<0)|(anchor+classes-127>127),-1e9);source.append(dict(record_index=j,mode_pitch=anchor+int(z.argmax())-127,target_pitch=row['target']['pitch'],repeat_probability=float(z.softmax(-1)[127])));truth.append(dict(row['target'],wait_quarters=str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)))))
    first_pitch=next((i+1 for i,(e,t) in enumerate(zip(events,truth)) if e['pitch']!=t['pitch']),None);first_other=next((i+1 for i,(e,t) in enumerate(zip(events,truth)) if any(e[key]!=t[key] for key in ['role','written_duration_quarters','wait_quarters'])),None);cases.append(dict(roster_index=k,work=a['work'],same24=first_run(events),first_pitch_mismatch_within32=first_pitch,first_rhythm_mismatch_within32=first_other,steps=native,source_fed32=source));
  output.append(dict(seed=arm['seed'],variant=arm['variant'],cases=cases));print('TRACED',arm['seed'],arm['variant'],flush=True);assert sha(path.read_bytes())==info['weight_sha256']
 support={token:dict(positions=0,target_repeat=0,target_exit=0,target_pool_positions=0) for token in queries};full_support={q:dict(positions=0,target_repeat=0,target_exit=0) for q in query_full}
 for i in ids:
  row=rows[i];delta=row['target']['pitch']-row['observed'][-1]['pitch'];full=sha(input_bytes(views[i])+struct.pack('<i',row['observed'][-1]['pitch']))
  if full in full_support:
   full_support[full]['positions']+=1;full_support[full]['target_repeat' if delta==0 else 'target_exit']+=1
  for length in p['suffix_lengths']:
   for columns in [9,8,3]:
    key=suffix_key(views[i],length,columns)
    if key is None:continue
    token=(length,columns,sha(key))
    if token in support:
     q=support[token];q['positions']+=1;q['target_repeat' if delta==0 else 'target_exit']+=1;q['target_pool_positions']+=i in pool
 for arm in output:
  for c in arm['cases']:
   for step in c['steps']:
    step['full_input_support']=full_support[step['input_sha256']];step['suffix_support']={key:support[(int(key.split(':')[0]),int(key.split(':')[1]),digest)] for key,digest in step.pop('suffix_keys').items()}
 raw=(json.dumps(dict(protocol_sha256=sha(pf.read_bytes()),results=output,native_conditionals_checked=conditional_count,optimizer_updates=0,installed=False),indent=2)+'\n').encode();arc=ROOT/'training/research-archives/residual-contexts-v126/traces.json.gz';arc.parent.mkdir(parents=True,exist_ok=True);arc.write_bytes(gzip.compress(raw,mtime=0));(ROOT/'training/reports/residual-contexts-v126-archive.json').write_text(json.dumps(dict(archive_path=str(arc.relative_to(ROOT)),uncompressed_sha256=sha(raw),protocol_sha256=sha(pf.read_bytes()),native_conditionals_checked=conditional_count,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
