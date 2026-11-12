#!/usr/bin/env python3
"""Independent causal input reconstruction and onset verification, no optimization."""
import gzip,hashlib,importlib.util,json,math,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.context_failure_trace import describe_state
from training.observed_meter import advance,vector

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 p=ROOT/'training/reports/failure-onsets-v145.json';r=json.loads(p.read_text());pp=ROOT/'training/reports/failure-onsets-v145-protocol.json';assert sha(pp.read_bytes())==r['protocol_sha256'];protocol=json.loads(pp.read_text());compressed=(ROOT/r['raw_path']).read_bytes();assert sha(compressed)==r['raw_sha256'];raw=gzip.decompress(compressed);assert sha(raw)==r['raw_uncompressed_sha256'];results=json.loads(raw)
 rows,old,horn,_,new,_,_,_,_,_,_,nd,nw,hashes,vocals=mod('verify_source145','scripts/train-prefix-memory-v131.py').setup();assert hashes==protocol['source_hashes'];anchors=Counter(rows[i]['observed'][-1]['pitch'] for i in old+horn+new+vocals);assert {str(k):v for k,v in anchors.items()}==r['train_anchor_histogram'];fr,roster,fv,ft,fs=mod('verify_fresh145','scripts/evaluate-future-attacks-v113.py').prepare();replayed=source_replayed=events_checked=0
 byline={}
 for i,row in enumerate(fr):byline.setdefault((row['canonical_work'],row['source_line']),[]).append(i)
 for ids in byline.values():ids.sort(key=lambda i:fr[i]['source_target_event_index'])
 for result in results:
  info=next(a for a in protocol['models'] if a['arm']==result['arm'] and a['seed']==result['seed']);path=ROOT/info['weight_path'];assert sha(path.read_bytes())==info['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(path)));model.eval()
  for case in result['cases']:
   events=case['events'];pitches=[e['pitch'] for e in events];assert len(events)==len(case['self_trace96'])==96
   expected_bound=next((i for i,p in enumerate(pitches) if p==0 or p==127),None);expected_direction=None
   for i in range(73):
    delta=[pitches[j+1]-pitches[j] for j in range(i,i+23)]
    if set(delta).issubset({1,2}) or set(delta).issubset({-1,-2}):expected_direction=i;break
   assert expected_bound==case['onsets']['first_physical_midi_bound_attack'] and expected_direction==case['onsets']['first_directional24_window_start']
   if case['kind']=='real':
    i=roster[case['identity']]['record_index'];context=list(fr[i]['observed']);timing=list(ft[i]);state=fs[i];ids=byline[(fr[i]['canonical_work'],fr[i]['source_line'])];start=ids.index(i);assert case['source_ids']==ids[start:start+32]
    for prev,nxt in zip(case['source_ids'],case['source_ids'][1:]):assert fr[prev]['source_target_event_index']==fr[nxt]['source_previous_event_index']
    with torch.no_grad():
     for j in [0,15,31]:
      index=case['source_ids'][j];x=torch.tensor([fv[index]]);n=torch.tensor([len(fv[index])]);desc=describe_state(x,n,model(x,n),nd,nw);desc['train_anchor_positions']=anchors[desc['anchor']];assert desc==case['source_trace32'][j];source_replayed+=1
   else:context=[dict(role='note',pitch=case['identity'],written_duration_quarters='1/2')];timing=[vector((4,4),'0')];state=dict(meter=(4,4),phase_quarters='0')
   meter=state['meter'];phase=state['phase_quarters'];steps={0,31,63,95}|{i for k,i in case['onsets'].items() if i is not None and k in ['first_physical_midi_bound_attack','first_directional24_window_start','first_unseen_train_anchor_step']}
   for step,(event,saved) in enumerate(zip(events,case['self_trace96'])):
    assert saved['anchor']==context[-1]['pitch'] and saved['context_events']==len(context) and saved['train_anchor_positions']==anchors[context[-1]['pitch']]
    assert saved['clock_features']==torch.tensor(timing[-1]).tolist();events_checked+=1
    if step in steps:
     # Independently implement native feature ordering and adjacent reset within current window.
     values=[];previous=None;roles={'note':0,'grace':1,'rest':2,'skip':3,'multirest':4}
     for token,clock in zip(context,timing):
      pitch=token['pitch'];adj=255 if pitch is None or previous is None else pitch-previous+127
      values.append([adj,roles[token['role']],math.log1p(float(Fraction(token['written_duration_quarters'])))]+list(clock)+[0. if pitch is None else pitch/127.])
      if pitch is not None:previous=pitch
     x=torch.tensor([values]);n=torch.tensor([len(values)])
     with torch.no_grad():desc=describe_state(x,n,model(x,n),nd,nw)
     desc['train_anchor_positions']=anchors[desc['anchor']];assert desc==saved;replayed+=1
    phase=advance(meter,phase,context[-1])
    if Fraction(event['wait_quarters'])>0:
     rest=dict(role='rest',pitch=None,written_duration_quarters=event['wait_quarters']);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
    context.append({k:event[k] for k in ['role','pitch','written_duration_quarters']});timing.append(vector(meter,phase));context=context[-64:];timing=timing[-64:]
  print('VERIFIED',result['arm'],result['seed'],flush=True)
 assert r['all_native96_exact_replays']==180 and r['all_real_initial_conditionals_exact']==120
 output=dict(all_checks_passed=True,audit_sha256=sha(p.read_bytes()),independently_reconstructed_self_input_queries=replayed,source_context_queries=source_replayed,all_causal_anchor_clock_states_checked=events_checked,scope='Native audit itself replays all180unchanged96trajectories. This independent verifier reconstructs features/clock from raw source or archived generated events at fixed/onset queries, checks every anchor/clock/length and independent onset detection, source-chain work/line/adjacency and selected source queries. Generated events used only to reconstruct their own causal history, never assigned original-source targets.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/failure-onsets-v145-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
