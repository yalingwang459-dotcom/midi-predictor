"""Independently verify adaptation labels, causal boundary and split exclusion."""
import collections,gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.notochord_event_prefix import encode_event_prefix
r=json.loads((ROOT/'training/reports/notochord-v286-data.json').read_text());p=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz';assert hashlib.sha256(p.read_bytes()).hexdigest()==r['rows_sha256'];rows=json.loads(gzip.decompress(p.read_bytes()));source=[]
for f in r['source_files']:
 p=ROOT/f['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'];source.extend(json.loads(gzip.decompress(p.read_bytes())))
assert len(rows)==r['rows'];seen=set();windows={'train':set(),'validation':set()}
for row in rows:
 key=row['line'],row['target'];assert key not in seen;seen.add(key);d=source[row['line']];i=row['target'];ps=[n['pitch'] for n in d['notes']];run=1
 for j in range(i-1,-1,-1):
  if ps[j]!=ps[i]:break
  run+=1
 expected=('repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit') if run>=3 else 'background'
 assert row['kind']==expected and row['preceding_same_run']==run and row['group']==d['group'];assert row['source_target_pitch']==ps[i+1];assert row['split']==r['group_split'][d['group']]
 events=encode_event_prefix(row['notes'],len(row['notes'])-1,80)['events'];assert events==row['events'];boundary=row['target_event_index'];assert boundary==len(events)-2 and events[boundary]['pitch']==ps[i+1] and events[boundary]['vel']>0 and events[boundary-1]['vel']==0
 assert len(events[:boundary])==2*(len(row['notes'])-1)
for split in ('train','validation','quarantine'):
 assert dict(collections.Counter(d['kind'] for d in rows if d['split']==split))==r['counts'][split]
a={d['group'] for d in rows if d['split']=='train'};b={d['group'] for d in rows if d['split']=='validation'};assert a.isdisjoint(b)
# Full segment window recheck, independent normalized signature implementation.
from fractions import Fraction as F
for d in source:
 split=r['group_split'][d['group']]
 if split not in windows:continue
 ns=d['notes']
 for i in range(len(ns)-15):
  seq=ns[i:i+16];p0=seq[0]['pitch'];t0=F(str(seq[0]['start_beat']));windows[split].add(tuple((n['pitch']-p0,F(str(n['start_beat']))-t0,F(str(n['duration_beats']))) for n in seq))
assert windows['train'].isdisjoint(windows['validation'])
out=dict(complete=True,rows_verified=len(rows),source_labels_and_causal_boundaries_verified=True,groups_disjoint=True,normalized_16_note_windows_disjoint=True,train_groups=len(a),validation_groups=len(b),native_contract_rejections=len(r['rejected_native_contract']),optimizer_updates=0,independent_pretraining_holdout=False)
(ROOT/'training/reports/notochord-v286-data-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
