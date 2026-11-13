#!/usr/bin/env python3
"""Independent trace/output alignment, including entry-versus-first-hold indexing."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=ROOT/'training/reports/cold-components-v155.json';r=json.loads(p.read_text());training=ROOT/'training/reports/source-context-expansion-v154-training.json';assert hashlib.sha256(training.read_bytes()).hexdigest()==r['parent_sha256'];original=json.loads(training.read_text());path=ROOT/r['archive'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['archive_sha256'];data=json.loads(gzip.decompress(path.read_bytes()));states=0;cases=0;holds=[]
 for a in data:
  ref=next(x for x in original['results'] if x['seed']==a['seed'] and x['arm']=='source_voice_expansion');assert len(a['cases'])==len(ref['cold_cases96'])
  for c,expected in zip(a['cases'],ref['cold_cases96']):
   assert c['start_pitch']==expected['start_pitch'];trace=c['trace'];events=expected['events'];assert len(trace)==len(events)==96
   for index,(t,e) in enumerate(zip(trace,events)):
    anchor=c['start_pitch'] if index==0 else events[index-1]['pitch'];assert t['anchor']==anchor;assert t['combined']['mode_interval']==e['pitch']-anchor;assert 1<=t['context_events']<=64
    for name in ['core','residual','combined']:
     q=t[name];assert 0<=q['mode_probability']<=1 and q['runner_up_margin']>=0 and q['entropy_nats']>=0;assert abs(q['negative_mass']+q['zero_mass']+q['positive_mass']-1)<2e-6
    states+=1
   pitches=[e['pitch'] for e in events];first=next((i for i in range(73) if len(set(pitches[i:i+24]))==1),None);assert first==c['onsets']['first_same24_window_start']
   if first is not None:assert trace[first+1]['combined']['mode_interval']==0;holds.append((a['seed'],trace[first+1]))
   cases+=1
 summary=json.loads((ROOT/'training/reports/cold-components-v155-first-repeat.json').read_text())
 for r in summary['summaries']:
  selected=[t for seed,t in holds if seed==r['seed']];assert r['states']==selected;assert r['core_repeat_modes']==sum(t['core']['mode_interval']==0 for t in selected);assert r['residual_repeat_modes']==sum(t['residual']['mode_interval']==0 for t in selected)
 out=dict(raw_cold96_cases_verified=cases,all_conditional_states_verified=states,first_hold_states_verified=len(holds),model_changed=False,optimizer_updates=0,scope='Alignment/probability invariants, not independent full-logit reconstruction or causal proof.')
 (ROOT/'training/reports/cold-components-v155-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
