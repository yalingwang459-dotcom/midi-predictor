#!/usr/bin/env python3
"""All-seed/all-milestone paired structure and timing diagnostics, no selection."""
import hashlib,json,math
from collections import Counter
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def describe(case):
 events=case['events'];pitched=[e for e in events if e.get('pitch') is not None]
 durations=Counter(str(e['written_duration_quarters']) for e in events)
 waits=Counter(str(e['wait_quarters']) for e in events)
 p=[e['pitch'] for e in pitched];delta=[b-a for a,b in zip(p,p[1:])]
 return dict(n=len(events),durations=dict(durations),waits=dict(waits),unique_durations=len(durations),unique_waits=len(waits),duration_changes=sum(a['written_duration_quarters']!=b['written_duration_quarters'] for a,b in zip(events,events[1:])),positive_waits=sum(Fraction(e['wait_quarters'])>0 for e in events),same_pitch=sum(d==0 for d in delta),one_two_semitone=sum(abs(d) in (1,2) for d in delta),larger_intervals=sum(abs(d)>2 for d in delta),interval_entropy=-sum((n/len(delta))*math.log2(n/len(delta)) for n in Counter(delta).values()) if delta else 0)

def main():
 files=[ROOT/'training/reports/transition-replay-v144-training.json',ROOT/'training/reports/importance-replay-v146-training.json'];reports=[json.loads(f.read_text()) for f in files];assert all(r['complete'] for r in reports)
 results=[]
 for control in reports[0]['results']:
  arm=next(a for a in reports[1]['results'] if a['seed']==control['seed'])
  assert arm['initial_state_sha256']==control['initial_state_sha256']
  for c,p in zip(control['curve'],arm['curve']):
   assert c['updates']==p['updates'] and c['schedule_sha256']==p['schedule_sha256'] and c['input_schedule_sha256']==p['input_schedule_sha256'] and c['requested_context_lengths']==p['requested_context_lengths']
   paired={}
   for key in ['cases96','cold_cases96']:
    assert len(c[key])==len(p[key]);case_results=[]
    for a,b in zip(c[key],p[key]):
     identity='start_pitch' if key=='cold_cases96' else 'roster_index';assert a[identity]==b[identity]
     case_results.append(dict(identity=a[identity],control=describe(a),importance_replay=describe(b)))
    paired[key]=case_results
   results.append(dict(seed=arm['seed'],updates=p['updates'],control_summary=c['summary96'],replay_summary=p['summary96'],control_cold_summary=c['cold_summary96'],replay_cold_summary=p['cold_summary96'],paired=paired,control_source={k:c[k] for k in ['old_validation','reserved_source','purcell_long']},replay_source={k:p[k] for k in ['old_validation','reserved_source','purcell_long']}))
 risk_path=ROOT/'training/reports/context-suffix-v140-training.json';risk=json.loads(risk_path.read_text());assert risk['complete']
 for record in results:
  point=next(p for a in risk['results'] if a['seed']==record['seed'] for p in a['curve'] if p['updates']==record['updates']);record['risk_reference_summary96']=point['summary96'];record['risk_reference_cold_summary96']=point['cold_summary96']
 out=dict(risk_reference_sha256=hashlib.sha256(risk_path.read_bytes()).hexdigest(),scope='All fixed seeds/milestones paired. Descriptive duration/interval variety is not a reward target, aesthetic score or model acceptance. No ranking, sampling or output edit.',report_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},results=results,music_quality_verified=False,installed=False)
 (ROOT/'training/reports/importance-replay-v146-paired.json').write_text(json.dumps(out,indent=2)+'\n')
 for r in results:
  if r['updates']!=512:continue
  print(r['seed'],r['replay_summary'],r['replay_cold_summary'])
  for key in ['cases96','cold_cases96']:
   for arm in ['control','importance_replay']:
    cases=[c[arm] for c in r['paired'][key]];print(key,arm,'duration_variety_cases',sum(c['unique_durations']>1 for c in cases),'positive_wait_cases',sum(c['positive_waits']>0 for c in cases),'larger_interval_cases',sum(c['larger_intervals']>0 for c in cases))
if __name__=='__main__':main()
