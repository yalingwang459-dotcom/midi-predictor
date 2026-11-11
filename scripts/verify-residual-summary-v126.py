#!/usr/bin/env python3
"""Check source mismatch positions, motion metadata and concrete source witnesses."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
from training.causal_trace_contexts import causal_contexts,suffix_key

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 manifest=json.loads((ROOT/'training/reports/residual-contexts-v126-archive.json').read_text());raw=gzip.decompress((ROOT/manifest['archive_path']).read_bytes());assert hashlib.sha256(raw).hexdigest()==manifest['uncompressed_sha256'];r=json.loads(raw);summaryfile=ROOT/'training/reports/residual-contexts-v126-summary.json';summary=json.loads(summaryfile.read_text());training=json.loads((ROOT/'training/reports/repeat-replay-v125-training.json').read_text());fresh=mod('fresh_summary_verify126','scripts/evaluate-future-attacks-v113.py');fr,roster,_,ft,fs=fresh.prepare();lines=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/notation-lines.json').read_text())['lines'];base=mod('setup_summary_verify126','scripts/train-complete-expansion-v121.py');rows,old,horn,_,new,views,*_=base.setup();ids=old+horn+new;coverage={}
 def equal(ps):
  run=0
  for pitch in reversed(ps):
   if pitch!=ps[-1]:break
   run+=1
  return run
 for name,pool in [('old',old),('horn',horn),('complete',new)]:
  coverage[name]={}
  for threshold in [2,3,4,8,16]:
   counts=Counter()
   for i in pool:
    ps=[t['pitch'] for t in rows[i]['observed'] if t['pitch'] is not None]
    if equal(ps)>=threshold:counts['repeat' if rows[i]['target']['pitch']==ps[-1] else 'exit']+=1
   coverage[name][str(threshold)]=dict(counts)
 witness_index={(w['seed'],w['roster_index']):w for w in summary['confirmed_targeted8event_witnesses']};motion_count=0;mismatch_count=0
 for arm,prior,compact in zip(r['results'],training['results'],summary['results']):
  assert (arm['seed'],arm['variant'])==(prior['seed'],prior['variant'])==(compact['seed'],compact['variant']);residuals={c['roster_index']:c for c in compact['residuals']};assert len(residuals)==compact['same24_cases']
  for case,entry,stored in zip(arm['cases'],roster,prior['curve'][-1]['cases96']):
   k=case['roster_index'];row=fr[entry['record_index']];events=stored['events'];tokens,_=encode_written_events(lines[entry['line']]['resolved_events'],include_silence=True);targets=[i for i in range(entry['source_target_event_index'],len(tokens)) if tokens[i]['pitch'] is not None][:32];assert len(targets)==32;previous=row['source_previous_event_index'];truth=[]
   for target in targets:
    wait=sum((Fraction(tokens[i]['written_duration_quarters']) for i in range(previous+1,target) if tokens[i]['pitch'] is None),Fraction(0));truth.append(dict(tokens[target],wait_quarters=str(wait)));previous=target
   pitch_first=next((i+1 for i,(e,t) in enumerate(zip(events,truth)) if e['pitch']!=t['pitch']),None);rhythm_first=next((i+1 for i,(e,t) in enumerate(zip(events,truth)) if any(e[key]!=t[key] for key in ['role','written_duration_quarters','wait_quarters'])),None);assert pitch_first==case['first_pitch_mismatch_within32'] and rhythm_first==case['first_rhythm_mismatch_within32'];mismatch_count+=1;contexts=list(causal_contexts(row,ft[entry['record_index']],fs[entry['record_index']],events))
   for (_,observed),step in zip(contexts,case['steps']):
    ps=[t['pitch'] for t in observed if t['pitch'] is not None];direction=0 if len(ps)<2 else (ps[-1]>ps[-2])-(ps[-1]<ps[-2]);run=0
    for i in range(len(ps)-1,0,-1):
     delta=ps[i]-ps[i-1]
     if abs(delta) in (1,2) and (1 if delta>0 else -1)==direction:run+=1
     else:break
    assert step['observed_motion']==dict(anchor=ps[-1],direction=direction,step_intervals=run,equal_attacks=equal(ps));motion_count+=1
   if case['same24']:
    detail=residuals[k];assert detail['same24']==case['same24'] and detail['first_pitch_mismatch_within32']==pitch_first and detail['first_rhythm_mismatch_within32']==rhythm_first
    for marker in detail['markers']:
     original=case['steps'][marker['step']-1];assert all(original[key]==value for key,value in marker.items())
    if arm['variant']=='repeat_tail':
     w=witness_index[arm['seed'],k];view=contexts[case['same24']['confirmed_step']-1][0];key=suffix_key(view,8,3);matches=[i for i in ids if suffix_key(views[i],8,3)==key];assert matches==[d['record_index'] for d in w['source_positions']]
     for source in w['source_positions']:
      i=source['record_index'];assert source['actual_next_delta']==rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'];assert source['work']==rows[i]['canonical_work'] and source['line']==rows[i]['source_line'] and source['source_previous_event_index']==rows[i]['source_previous_event_index']
 candidate=json.loads((ROOT/'training/reports/repeat-candidates-v126.json').read_text());poolraw=gzip.decompress((ROOT/candidate['archive_path']).read_bytes());assert hashlib.sha256(poolraw).hexdigest()==candidate['uncompressed_sha256'];expected=[]
 for name,pool in [('old',old),('horn',horn),('complete',new)]:
  for i in pool:
   ps=[t['pitch'] for t in rows[i]['observed'] if t['pitch'] is not None]
   if equal(ps)>=3:expected.append(dict(record_index=i,cohort=name,row=rows[i]))
 assert [json.loads(line) for line in poolraw.splitlines()]==expected and len(expected)==249
 assert candidate['cohort_counts']=={name:values['3'] for name,values in coverage.items()}
 out=dict(all_checks_passed=True,replay_candidate_rows_verified=249,summary_sha256=hashlib.sha256(summaryfile.read_bytes()).hexdigest(),native_motion_states_verified=motion_count,source_mismatch_pairs_verified=mismatch_count,train_equal_tail_coverage=coverage,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/residual-contexts-v126-summary-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
