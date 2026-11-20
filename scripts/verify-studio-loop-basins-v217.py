"""Independent pattern detector, replay hashes and native trace integrity checks."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def detect(p):
 out={};spec=[('same4',4),('same8',8),('alternating8',8),('constant_interval8',9),('same_direction12',13)]
 for kind,w in spec:
  for start in range(len(p)-w+1):
   q=p[start:start+w];d=[b-a for a,b in zip(q,q[1:])]
   ok=(len(set(q))==1 if kind.startswith('same') and kind!='same_direction12' else len(set(q))==2 and all(q[i]==q[i%2] for i in range(w)) if kind=='alternating8' else len(set(d))==1 and d[0]!=0 if kind=='constant_interval8' else all(v>0 for v in d) or all(v<0 for v in d))
   if ok:out[kind]=dict(completed_at=start+w,start=start,pattern=q);break
 return out
r=json.loads((ROOT/'training/reports/studio-loop-basins-v217.json').read_text());p=json.loads((ROOT/'training/reports/studio-loop-basins-v217-protocol.json').read_text());assert digest(ROOT/'training/reports/studio-loop-basins-v217-protocol.json')==r['protocol_sha256'];assert digest(ROOT/'training/reports/studio-capacity-v216.json')==p['parent_report_sha256'];assert len(r['results'])==48
assert detect([60]*8)['same8']['start']==0;assert detect([60,62]*4)['alternating8']['completed_at']==8;assert detect(list(range(60,73)))['same_direction12']['completed_at']==13
branches=0;flagged=0;cache_checks=0
for row in r['results']:
 assert detect(row['base']['pitches'])==row['first_patterns'];flagged+=bool(row['first_patterns'])
 for out in [row['base']]+[b['result'] for b in row['branches']]:
  assert out['cache_argmax_mismatches']==0;cache_checks+=len(out['cache_checked_steps']);assert out['pitches']==[x['pitch'] for x in out['events']];assert out['generated_count']==len(out['events'])==len(out['raw']);assert all(0<=n['pitch']<=127 and n['duration_beats']>0 and n['start_beat']+n['duration_beats']<=256 for n in out['events']);assert all(b['start_beat']>a['start_beat'] for a,b in zip(out['events'],out['events'][1:]))
 if row['first_patterns']:
  start=min(q['start'] for q in row['first_patterns'].values());assert len(row['branches'])==5
  for b in row['branches']:
   assert detect(b['result']['pitches'])==b['first_patterns'];branches+=1
   if b['edited_last_pitch_by']==0:assert b['result']['events'][:24-start]==row['base']['events'][start:]
assert flagged==12 and branches==60
out=dict(complete=True,baseline_trajectories=48,branch_trajectories=branches,flagged_baselines=flagged,independent_first_pattern_detection_verified=True,unchanged_branch_event_identity_verified=True,cache_checks_without_argmax_mismatch=cache_checks,new_optimizer_updates=0,report_sha256=digest(ROOT/'training/reports/studio-loop-basins-v217.json'),music_quality_verified=False)
(ROOT/'training/reports/studio-loop-basins-v217-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
