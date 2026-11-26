"""Verify all manifest hashes and independently reconstruct every reported match."""
import gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1];p=json.loads((ROOT/'training/reports/instrument-lineage-v296-protocol.json').read_text());r=json.loads((ROOT/'training/reports/instrument-lineage-v296.json').read_text());candidate=ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz';assert hashlib.sha256(candidate.read_bytes()).hexdigest()==p['candidate_sha256'];ss={s['segment']:s for s in json.loads(gzip.decompress(candidate.read_bytes()))}
for f in p['files']:assert hashlib.sha256((ROOT/f['path']).read_bytes()).hexdigest()==f['sha256']
assert len(p['files'])==r['source_files']==404 and len(r['per_file'])==404;cache={};signatures={}
for hit in r['hits']:
 path=ROOT/hit['path']
 if str(path) not in cache:
  data=json.loads(gzip.decompress(path.read_bytes()));index={}
  for row in data:
   if not row.get('notes'):continue
   ns=row['notes'];group=row['group']
   for i in range(len(ns)-15):
    seq=ns[i:i+16];origin=F(str(seq[0]['start_beat'])).limit_denominator(9600);pitch0=seq[0]['pitch'];sig=tuple((n['pitch']-pitch0,F(str(n['start_beat'])).limit_denominator(9600)-origin,F(str(n['duration_beats'])).limit_denominator(9600)) for n in seq);index.setdefault((group,hashlib.sha256(repr(sig).encode()).hexdigest()),sig)
  cache[str(path)]=index
 assert (hit['historical_group'],hit['signature_sha256']) in cache[str(path)]
 historical=cache[str(path)][hit['historical_group'],hit['signature_sha256']]
 for w in hit['candidate_windows']:
  s=ss[w['segment']];assert s['group']==w['group'];ns=s['notes'][w['offset']:w['offset']+16];assert len(ns)==16;tpb=s['ticks_per_quarter'];p0=ns[0]['pitch'];t0=ns[0]['onset_tick'];sig=tuple((n['pitch']-p0,F(n['onset_tick']-t0,tpb),F(n['duration_tick'],tpb)) for n in ns);assert sig==historical;signatures[hit['signature_sha256']]=dict(distinct_pitches=len({n['pitch'] for n in ns}),relative_pitches=[n['pitch']-p0 for n in ns])
blocked={w['group'] for h in r['hits'] for w in h['candidate_windows']};assert all(d['historical_pattern_hit']==(d['group'] in blocked) for d in r['group_disposition']);assert set(r['protected_exact_group_names_represented'])|set(r['protected_exact_group_names_not_represented'])==set(p['protected_groups'])
out=dict(complete=True,manifest_hashes_verified=404,reported_source_pattern_records_verified=len(r['hits']),distinct_patterns=len(signatures),candidate_windows_and_source_notes_matched=True,protected_coverage_gaps_explicit=True,pattern_descriptions=signatures,scope='Verifies positive matches and manifest integrity, not independent reexecution of all104324negative windows. Common motifs do not prove duplicate works or copying. No final-test or training clearance.',models_loaded=False,optimizer_updates=0,training_admitted=False)
(ROOT/'training/reports/instrument-lineage-v296-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='pattern_descriptions'},indent=2))
