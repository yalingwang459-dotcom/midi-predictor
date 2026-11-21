"""Independent saved-rectangle overlap counts and witness arithmetic."""
import json,gzip,hashlib
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 pp=ROOT/'training/reports/studio-clock-conflict-v242-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-clock-conflict-v242.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];prior=ROOT/'training/reports/studio-probability-selection-v241.json';assert sha(prior)==p['prior_sha256'];manifest=json.loads(prior.read_text());total=0
 for run in manifest['runs']:
  assert sha(ROOT/run['trace_path'])==run['trace_sha256'];rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()))
  for mode in ['greedy','pitch_sample','all_sample']:
   counts=Counter()
   for row in rows:
    if row['mode']!=mode:continue
    previous_end=(len(json.loads((ROOT/'training/reports/studio-probability-selection-v241-protocol.json').read_text())['cases'][row['case_index']]['pitches'])-1)*.5+.5;had=False
    for i,n in enumerate(row['events']):
     overlap=n['start_beat']<previous_end-1e-8;counts['events']+=1;counts['overlap_events']+=overlap
     if overlap:
      counts['overlap_after_AI_duration' if i else 'overlap_after_user_prefix']+=1
      if not had:counts['first_overlap_cases']+=1;had=True
     previous_end=n['start_beat']+n['duration_beats'];total+=1
   target=next(x for x in r['rows'] if x['seed']==run['seed'] and x['arm']==run['arm'] and x['mode']==mode)['counts']
   for key in ['events','overlap_events','first_overlap_cases','overlap_after_AI_duration','overlap_after_user_prefix']:assert counts.get(key,0)==target.get(key,0)
 for w in r['witnesses']:assert abs(float(Q(w['onset_delta'])-Q(w['current_duration']))-w['actual_gap'])<1e-7;assert Q(w['diagnostic_current_duration_plus_wait'])==Q(w['current_duration'])+Q(w['silence_head'])
 assert total==r['accepted_events_checked']==19584;assert all(not s['identity_violations'] for s in r['source_checks']);out=dict(complete=True,report_sha256=sha(rp),saved_rectangle_overlap_counts_independently_reproduced=True,events_checked=total,witness_arithmetic_verified=True,optimizer_updates=0,model_queries=0,scope='Independent geometry/count replay; source-label checks and causal visible-duration identity remain primary audit assertions, not GUI instrumentation or neural cause proof.')
 (ROOT/'training/reports/studio-clock-conflict-v242-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
