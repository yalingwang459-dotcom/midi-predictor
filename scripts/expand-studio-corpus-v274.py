"""All remaining candidate collection groups, frozen source preflight, resumable."""
import json,gzip,hashlib,subprocess,importlib.util,tarfile,io,traceback
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('v267',ROOT/'scripts/expand-studio-lieder-v267.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
 rp=ROOT/'training/reports/studio-corpus-v274.json'
 if rp.exists():print('Completed frozen source audit; no new work');return
 cp=ROOT/'training/research-archives/studio-lieder-v263/catalog.json.gz';catalog=json.loads(gzip.decompress(cp.read_bytes()));seen=set()
 for name,key in [('studio-lieder-v263-protocol.json','pilot'),('studio-lieder-v267-protocol.json','roster')]:seen.update(x['collection_group'] for x in json.loads((ROOT/'training/reports'/name).read_text())[key])
 roster=sorted([x for x in catalog if x['split']=='train_source_candidate_NOT_admitted' and x['collection_group'] not in seen],key=lambda x:x['path']);assert len(roster)==327
 pp=ROOT/'training/reports/studio-corpus-v274-protocol.json';p=dict(date='2026-11-25',revision=m.m.old.REV,catalog_sha256=sha(cp.read_bytes()),roster=roster,selection='ALL327 score files in remaining159unseen candidate collection groups; no content ranking, replacements or reserved/legacy-excluded bodies. Fixed before parsing. Previous v263/v267collection groups excluded in full.',contract='Same v263 strict rights and explicit one-lyric-vocal role; v264 complete ordinary measures and independent music21 sounding-pitch/local-offset/duration verification. Ties/rests/graces boundaries, unsupported navigation scores quarantined, not full score traversal.',training_admitted=False,optimizer_updates=0,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
 folder=ROOT/'training/research-archives/studio-corpus-v274';folder.mkdir(exist_ok=True);cache=ROOT/'training/source-candidates/studio-corpus-v274';cache.mkdir(exist_ok=True);rows=[];events=[]
 for i,x in enumerate(roster):
  result=cache/f'{i:03}.json';src=cache/f'{i:03}.mxl';ev=cache/f'{i:03}-events.json.gz'
  if result.exists():
   row=json.loads(result.read_text());assert row['protocol_sha256']==sha(pp.read_bytes());assert row['path']==x['path']
   if row.get('source_sha256'):assert sha(src.read_bytes())==row['source_sha256']
   if row['eligible']:assert sha(ev.read_bytes())==row['events_sha256'];events.append(json.loads(gzip.decompress(ev.read_bytes())))
   rows.append(row);continue
  row=dict(source=i,**x,protocol_sha256=sha(pp.read_bytes()),eligible=False)
  try:
   if src.exists():raw=src.read_bytes()
   else:
    last=None
    for attempt in range(3):
     try:raw=subprocess.check_output(['git','-C',str(m.m.old.REPO),'show',m.m.old.REV+':'+x['path']],timeout=30);break
     except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:last=e
    else:raise RuntimeError('source fetch failed after3 bounded attempts: '+type(last).__name__)
    src.write_bytes(raw)
   assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==x['git_blob'];row['source_sha256']=sha(raw);role=m.m.old.inspect(raw);data=m.m.extract(raw,role['voice_part_id']);count=m.m.independent(raw,role['voice_part_id'],data['checks']);payload=dict(source=i,**data);blob=gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0);ev.write_bytes(blob);events.append(payload);long=[a for a in data['segments'] if len(a)>=17];row.update(eligible=True,voice_part_id=role['voice_part_id'],independent_notes_checked=count,segments=len(data['segments']),long_segments=len(long),potential_targets=sum(len(a)-1 for a in long),events_sha256=sha(blob))
  except Exception as e:
   row['reason']=type(e).__name__+': '+str(e);row['failure_kind']='source_parser_or_verification_quarantine';(cache/f'{i:03}-failure.txt').write_text(traceback.format_exc())
  tmp=result.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,ensure_ascii=False)+'\n');tmp.replace(result);rows.append(row);print(i+1,'/',len(roster),x['composer'],row.get('potential_targets',row.get('reason')),flush=True)
 archive=folder/'source-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for file in sorted(cache.iterdir()):t.add(file,arcname=file.name)
 ep=folder/'events.json.gz';ep.write_bytes(gzip.compress(json.dumps(events,separators=(',',':')).encode(),mtime=0));coverage=Counter();support=defaultdict(set)
 for d in events:
  for segment in d['segments']:
   if len(segment)<17:continue
   ps=[n['pitch'] for n in segment]
   for i in range(3,len(ps)-1):
    if len(set(ps[i-3:i+1]))==1:
     kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit';coverage[(str(segment[i]['meter']),kind)]+=1;support[kind].add(rows[d['source']]['collection_group'])
 out=dict(complete=True,protocol_sha256=sha(pp.read_bytes()),source_archive_sha256=sha(archive.read_bytes()),events_sha256=sha(ep.read_bytes()),roster_scores=len(roster),collection_groups=len({x['collection_group'] for x in roster}),composer_names=len({x['composer'] for x in roster}),eligible_scores=sum(x['eligible'] for x in rows),independent_notes_checked=sum(x.get('independent_notes_checked',0) for x in rows),long_segments=sum(x.get('long_segments',0) for x in rows),potential_targets=sum(x.get('potential_targets',0) for x in rows),coverage=[dict(meter=k[0],kind=k[1],positions=v) for k,v in sorted(coverage.items())],supporting_collections={k:sorted(v) for k,v in support.items()},results=rows,models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,music_quality_verified=False,limits='Source-preflight expansion only; accompanied voice, not independent instrumental melody gold. Every failure retained, no reserved bodies, incomplete source traversal, canonical aliases/near-duplicate and runtime/target checks still needed. Project CC0declaration not global underlying composition/prior-weight clearance.')
 rp.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print('COMPLETE',out['eligible_scores'],out['potential_targets'],out['coverage'],flush=True)
if __name__=='__main__':main()
