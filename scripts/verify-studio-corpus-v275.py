"""Recover source targets, exact label filtering and whole-group quarantine."""
import json,gzip,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
r=json.loads((ROOT/'training/reports/studio-expanded-v275.json').read_text());folder=ROOT/'training/research-archives/studio-expanded-v275';cp=folder/'candidate-segments.json.gz';kp=folder/'research-eligible-segments.json.gz';assert sha(cp)==r['candidate_sha256'];assert sha(kp)==r['retained_candidate_sha256'];rows=json.loads(gzip.decompress(cp.read_bytes()));kept=json.loads(gzip.decompress(kp.read_bytes()));v=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];quarantine=defaultdict(set);total=0;missing=Counter()
for row in rows:
 notes=row['notes'];source=row['source_rows'];assert len(notes)==len(source)>=17
 for i,t in enumerate(row['targets']):
  a,b=source[i:i+2];delta=(b['measure_index']-a['measure_index'])*Q(row['meter'][0]*4,row['meter'][1])+Q(b['onset'])-Q(a['onset']);assert t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration']);assert Q(t['onset_delta_quarters'])==delta;assert Q(t['silence_quarters'])==delta-Q(a['duration'])==0;total+=1
  for head,field in [('durations','duration_quarters'),('waits','silence_quarters'),('deltas','onset_delta_quarters')]:
   if Q(t[field]) not in set(map(Q,v[head])):missing[head,t[field]]+=1;quarantine[row['group']].add('unsupported_timing_label')
for hit in r['exact_historical_collisions']:quarantine[rows[hit['candidate'][0]]['group']].add('exact16_historical_overlap')
# Reconstruct actual cross-collection content screen from stored note arrays.
pool=defaultdict(set)
for row in rows:
 ns=row['notes'];t=tuple((b['pitch']-a['pitch'],str(Q(str(a['duration_beats']))),str(Q(str(b['start_beat']))-Q(str(a['start_beat'])))) for a,b in zip(ns,ns[1:]))
 for i in range(len(t)-14):pool[t[i:i+15]].add(row['group'])
for groups in pool.values():
 if len(groups)>1:
  for group in groups:quarantine[group].add('exact16_cross_collection_overlap')
assert {k:sorted(v) for k,v in quarantine.items()}==r['quarantined_collections'];assert kept==[x for x in rows if x['group'] not in quarantine];assert total==r['targets']==5680;assert sum(len(x['targets']) for x in kept)==r['retained_targets']==5662
coverage=Counter();support=defaultdict(set)
for row in kept:
 ps=[n['pitch'] for n in row['notes']]
 for i in range(3,len(ps)-1):
  if len(set(ps[i-3:i+1]))==1:
   kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit';coverage[kind]+=1;support[kind].add(row['group'])
assert dict(coverage)==r['retained_coverage'];assert r['runtime_parity_checks']==r['future_mutation_checks']==2*(r['targets']+r['segments']);assert not r['training_admitted']
out=dict(complete=True,original_targets_verified=total,retained_targets_verified=5662,retained_segments=len(kept),retained_collections=r['retained_collections'],retained_source_scores=len({x['source'] for x in kept}),quarantine_groups=r['quarantined_collections'],retained_coverage=dict(coverage),supporting_collections_per_kind={k:len(v) for k,v in support.items()},runtime_parity_checks=r['runtime_parity_checks'],future_mutation_checks=r['future_mutation_checks'],optimizer_updates=0,training_admitted=False,music_quality_verified=False)
(ROOT/'training/reports/studio-corpus-v275-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
