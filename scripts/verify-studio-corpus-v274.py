"""Archive, fixed selection and complete aggregate coverage reconstruction."""
import json,gzip,tarfile,hashlib
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
r=json.loads((ROOT/'training/reports/studio-corpus-v274.json').read_text());pp=ROOT/'training/reports/studio-corpus-v274-protocol.json';p=json.loads(pp.read_text());folder=ROOT/'training/research-archives/studio-corpus-v274';archive=folder/'source-evidence.tar.gz';ep=folder/'events.json.gz';assert sha(pp.read_bytes())==r['protocol_sha256'];assert sha(archive.read_bytes())==r['source_archive_sha256'];assert sha(ep.read_bytes())==r['events_sha256'];events=json.loads(gzip.decompress(ep.read_bytes()));catalog=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-lieder-v263/catalog.json.gz').read_bytes()));seen=set()
for name,key in [('studio-lieder-v263-protocol.json','pilot'),('studio-lieder-v267-protocol.json','roster')]:seen.update(x['collection_group'] for x in json.loads((ROOT/'training/reports'/name).read_text())[key])
expected=sorted([x for x in catalog if x['split']=='train_source_candidate_NOT_admitted' and x['collection_group'] not in seen],key=lambda x:x['path']);assert expected==p['roster'];assert len(expected)==len(r['results'])==327;byid={e['source']:e for e in events};raw_count=0
with tarfile.open(archive) as t:
 for row,spec in zip(r['results'],expected):
  i=row['source'];assert row['path']==spec['path'] and row['protocol_sha256']==r['protocol_sha256'];assert json.loads(t.extractfile(f'{i:03}.json').read())==row
  if 'source_sha256' in row:
   raw=t.extractfile(f'{i:03}.mxl').read();assert sha(raw)==row['source_sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==spec['git_blob'];raw_count+=1
  if row['eligible']:
   blob=t.extractfile(f'{i:03}-events.json.gz').read();assert sha(blob)==row['events_sha256'];assert json.loads(gzip.decompress(blob))==byid[i];assert len(byid[i]['checks'])==row['independent_notes_checked'];assert sum(len(s)-1 for s in byid[i]['segments'] if len(s)>=17)==row['potential_targets']
coverage=Counter();target_count=0
for d in events:
 for s in d['segments']:
  if len(s)<17:continue
  target_count+=len(s)-1;ps=[n['pitch'] for n in s]
  for i in range(3,len(ps)-1):
   if len(set(ps[i-3:i+1]))==1:coverage[(str(s[i]['meter']),'repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit')]+=1
assert target_count==r['potential_targets'];assert [dict(meter=k[0],kind=k[1],positions=v) for k,v in sorted(coverage.items())]==r['coverage'];assert r['optimizer_updates']==0 and not r['training_admitted'];failures=Counter(x['reason'].split(':',1)[0] for x in r['results'] if not x['eligible'])
out=dict(complete=True,fixed_roster_verified=327,source_bodies_verified=raw_count,candidate_only_no_reserved_bodies=True,eligible_scores=r['eligible_scores'],scores_with_long_segments=sum(x.get('potential_targets',0)>0 for x in r['results']),long_segment_targets_verified=target_count,coverage_reconstructed=r['coverage'],quarantine_exception_types=dict(failures),no_source_fetch_failures=all(x.get('source_sha256') for x in r['results']),optimizer_updates=0,training_admitted=False,music_quality_verified=False)
(ROOT/'training/reports/studio-corpus-v274-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
