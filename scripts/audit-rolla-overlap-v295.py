"""Finite indexed 16-note interval/rhythm audit, not exhaustive lineage clearance."""
import collections,gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def windows(ns):
 for i in range(len(ns)-15):
  seq=ns[i:i+16];p0=seq[0][0];t0=seq[0][1];yield tuple((p-p0,t-t0,d) for p,t,d in seq)
def ticknotes(ns,tpb):return [(n['pitch'],F(n['onset_tick'],tpb),F(n['duration_tick'],tpb)) for n in ns]
def floatnotes(ns):return [(n['pitch'],F(str(n['start_beat'])).limit_denominator(9600),F(str(n['duration_beats'])).limit_denominator(9600)) for n in ns]
paths=[ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz',ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz',ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz',ROOT/'training/research-archives/rieding-v293/candidate-events.json.gz'];index=collections.defaultdict(set)
for path in paths:
 for row in read(path):
  group=row['group']
  if 'source_performance' in row:
   d=row['source_performance'];ns=ticknotes(d['notes'],d['ticks_per_quarter'])
  else:ns=floatnotes(row['notes'])
  for sig in windows(ns):index[sig].add(group)
source=ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz';segments=read(source);hits=[];newindex=collections.defaultdict(set)
for s in segments:
 for w in windows(ticknotes(s['notes'],s['ticks_per_quarter'])):
  newindex[w].add(s['group'])
  if w in index:hits.append(dict(segment=s['segment'],old_groups=sorted(index[w]),signature_sha256=hashlib.sha256(repr(w).encode()).hexdigest()))
shared=[dict(groups=sorted(groups),signature_sha256=hashlib.sha256(repr(w).encode()).hexdigest()) for w,groups in newindex.items() if len(groups)>1]
out=dict(complete=True,indexed_source_files=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],candidate_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cross_index_hits=hits,new_collection_shared_windows=shared,indexed_windows=len(index),scope='Exact transposition-normalized16-note onset/duration patterns. Previous floating quarter times rationalized with maxdenominator9600 for indexing only; source notes unchanged. Partial finite pool, not exhaustive historical/protected/Lakh/alias/near-duplicate clearance. Any future split must keep intersecting collections together.',training_admitted=False,optimizer_updates=0)
(ROOT/'training/reports/rolla-v295-overlap.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('cross_index_hits','new_collection_shared_windows')},indent=2));print('cross_index_hits',len(hits),'cross_collection_shared_windows',len(shared))
