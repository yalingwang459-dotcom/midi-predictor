#!/usr/bin/env python3
"""Read-only pause/source and register-drift onset diagnostics for all frozen arms."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import batch,rollout
from training.relative_written_attack import masked_heads
from training.context_failure_trace import describe_state,first_directional24
from training.pitch_distribution_audit import trajectory_onsets,aggregate
from training.observed_meter import vector

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def summarize(trace):
 result=aggregate(trace)
 if trace:result.update(mean_pause_mass=sum(a['pause_mass'] for a in trace)/len(trace),pause_mode_fraction=sum(a['pause_mode'] for a in trace)/len(trace),unseen_train_anchor_fraction=sum(a['train_anchor_positions']==0 for a in trace)/len(trace),mean_anchor=sum(a['anchor'] for a in trace)/len(trace))
 return result

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=mod('data145','scripts/train-prefix-memory-v131.py').setup();fr,roster,fv,ft,fs=mod('fresh145','scripts/evaluate-future-attacks-v113.py').prepare();train=old+horn+new+vocals;anchor_counts=Counter(rows[i]['observed'][-1]['pitch'] for i in train)
 files=[ROOT/'training/reports/context-suffix-v140-training.json',ROOT/'training/reports/transition-replay-v144-training.json'];reports=[json.loads(p.read_text()) for p in files];assert all(r['complete'] and r['protocol']['source_hashes']==hashes for r in reports)
 archive=ROOT/'training/research-archives/failure-onsets-v145';archive.mkdir(exist_ok=False)
 protocol=dict(experiment='v145 read-only native failure onsets and source pause probes',models=[dict(arm=name,seed=a['seed'],**{k:a['curve'][-1][k] for k in ['weight_path','weight_sha256']}) for name,r in zip(['control','replay'],reports) for a in r['results']],source_hashes=hashes,training_report_hashes={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in files},selection='All4fixed finals, all30real prefixes and15synthetic single-note starts per model. Observe native96 unchanged. For real prefixes compare actual next32source contexts from the same initial position; source labels are not attached to divergent generated histories. Also all1673old validation rows, retaining all47actual pauses and every predicted pause.',onsets='First24note stepwise directional window, first0/127note, first anchor outside actual TRAINanchor support. Descriptive, not runtime triggers or musicality rules.',alignment='Source/self ordinal steps are not the same musical time after divergence; original future is not a unique answer for changed generated context. Synthetic one-note histories have no gold future.',support='TRAIN-only current-anchor histogram, unique source positions, no target/style retrieval in inference. Unseen anchor is not synonymous with bad music or a sole-cause proof.',optimizer_updates=0,installed=False)
 pp=ROOT/'training/reports/failure-onsets-v145-protocol.json';assert not pp.exists();pp.write_text(json.dumps(protocol,indent=2)+'\n')
 byline=defaultdict(list)
 for i,row in enumerate(fr):byline[row['source_line']].append(i)
 for key in byline:byline[key].sort(key=lambda i:fr[i]['source_target_event_index'])
 def describe(x,n,heads):
  info=describe_state(x,n,heads,nd,nw);info['train_anchor_positions']=anchor_counts[info['anchor']];return info
 results=[];exact_replays=0;initial_exact=0
 for model_info in protocol['models']:
  arm=model_info['arm'];seed=model_info['seed'];ref=next(a for a in reports[0 if arm=='control' else 1]['results'] if a['seed']==seed)['curve'][-1];path=ROOT/model_info['weight_path'];assert sha(path.read_bytes())==model_info['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(path)));model.eval();cases=[]
  for kind in ['real','cold']:
   expected=ref['cases96'] if kind=='real' else ref['cold_cases96']
   for k,case in enumerate(expected):
    if kind=='real':
     item=roster[k];i=item['record_index'];row=fr[i];timing=ft[i];state=fs[i];identity=k
    else:
     pitch=case['start_pitch'];row=dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]);timing=[vector((4,4),'0')];state=dict(meter=(4,4),phase_quarters='0');identity=pitch
    captured=[]
    def observe(m,args,heads):captured.append(describe(*args,heads))
    handle=model.register_forward_hook(observe)
    try:actual=rollout(model,row,timing,state,nd,nw,True,96)
    finally:handle.remove()
    assert actual['events']==case['events'] and actual['stopped']==case['stopped'] and len(captured)==len(actual['events'])==96;exact_replays+=1
    for event,info in zip(actual['events'],captured):assert event['pitch']==info['mode_pitch'] and event['written_duration_quarters']==info['duration_mode'] and event['wait_quarters']==info['wait_mode']
    onsets=trajectory_onsets(actual['events']);onsets['first_directional24_window_start']=first_directional24(actual['events']);onsets['first_unseen_train_anchor_step']=next((j for j,a in enumerate(captured) if a['train_anchor_positions']==0),None);onsets['first_full64_context_step']=next((j for j,a in enumerate(captured) if a['context_events']==64),None)
    result=dict(kind=kind,identity=identity,events=actual['events'],self_trace96=captured,onsets=onsets)
    if kind=='real':
     ids=byline[item['line']];start=ids.index(i);source_ids=ids[start:start+32];assert len(source_ids)==32;source=[]
     with torch.no_grad():
      for j in source_ids:
       x=torch.tensor([fv[j]]);n=torch.tensor([len(fv[j])]);source.append(describe(x,n,model(x,n)))
     assert source[0]==captured[0];initial_exact+=1;result.update(work=item['work'],source_ids=source_ids,source_trace32=source)
    cases.append(result)
   print('OBSERVED',arm,seed,kind,len(expected),flush=True)
  # Unmodified full observed contexts, exact original batch dimensions.
  dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};pause_rows=[];all_predictions=[]
  with torch.no_grad():
   for start in range(0,len(val),128):
    chunk=val[start:start+128];x,n,y,anchors=batch(rows,chunk,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();all_predictions.extend(pred)
    for offset,i in enumerate(chunk):
     source_wait=str(sum((Fraction(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']),Fraction(0)));actual=Fraction(source_wait)>0;predicted=pred[offset][3]>0 and Fraction(nw[pred[offset][3]])>0
     if not actual and not predicted:continue
     info=describe(x[offset:offset+1],n[offset:offset+1],[h[offset:offset+1] for h in heads]);pause_rows.append(dict(record_index=i,work=rows[i]['canonical_work'],source_wait=source_wait,actual_positive_wait=actual,predicted_positive_wait=predicted,context_last8=rows[i]['observed'][-8:],state=info,source_target=rows[i]['target']))
  if arm=='control':
   prior=json.loads((ROOT/'training/reports/conditional-changes-v143.json').read_text());entry=next(a for a in prior['results'] if a['arm']=='suffix_control' and a['seed']==seed and a['cohort']=='old_validation' and a['length']==64);records=json.loads(gzip.decompress((ROOT/entry['raw_path']).read_bytes()))
  else:
   prior=json.loads((ROOT/'training/reports/transition-replay-v144-evaluation.json').read_text());raw=json.loads(gzip.decompress((ROOT/prior['conditional_raw_path']).read_bytes()));records=next(a for a in raw if a['seed']==seed and a['cohort']=='old_validation' and a['length']==64)['records']
  assert all_predictions==[a[1] for a in records]
  result=dict(arm=arm,seed=seed,cases=cases,pause_rows=pause_rows,source32=summarize([s for c in cases if c['kind']=='real' for s in c['source_trace32']]),real_first32=summarize([s for c in cases if c['kind']=='real' for s in c['self_trace96'][:32]]),real_last32=summarize([s for c in cases if c['kind']=='real' for s in c['self_trace96'][64:]]),cold_first32=summarize([s for c in cases if c['kind']=='cold' for s in c['self_trace96'][:32]]),cold_last32=summarize([s for c in cases if c['kind']=='cold' for s in c['self_trace96'][64:]]));results.append(result)
 raw=json.dumps(results,separators=(',',':')).encode();out=archive/'all-traces.json.gz';out.write_bytes(gzip.compress(raw,mtime=0));report=dict(protocol_sha256=sha(pp.read_bytes()),raw_path=str(out.relative_to(ROOT)),raw_sha256=sha(out.read_bytes()),raw_uncompressed_sha256=sha(raw),all_native96_exact_replays=exact_replays,all_real_initial_conditionals_exact=initial_exact,train_anchor_histogram=dict(sorted(anchor_counts.items())),summaries=[{k:v for k,v in a.items() if k not in ['cases','pause_rows']} for a in results],optimizer_updates=0,installed=False,music_quality_verified=False)
 (ROOT/'training/reports/failure-onsets-v145.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
