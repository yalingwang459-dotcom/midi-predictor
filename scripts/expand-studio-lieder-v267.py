"""Frozen up-to-48-score CC0 source expansion, same strict preflight contract."""
import importlib.util,json,gzip,tarfile,hashlib,subprocess,io
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('v264',ROOT/'scripts/check-studio-crossbar-v264.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
 rp=ROOT/'training/reports/studio-lieder-v267.json';assert not rp.exists(),'Frozen completed evidence'
 cp=ROOT/'training/research-archives/studio-lieder-v263/catalog.json.gz';catalog=json.loads(gzip.decompress(cp.read_bytes()));old=json.loads((ROOT/'training/reports/studio-lieder-v263-protocol.json').read_text());seen={x['collection_group'] for x in old['pilot']};pool=defaultdict(list)
 for x in catalog:
  if x['split']=='train_source_candidate_NOT_admitted' and x['collection_group'] not in seen:pool[x['composer']].append(x)
 roster=[]
 for c in sorted(pool,key=lambda c:sha(('expand267|'+c).encode()))[:24]:
  groups=set()
  for x in sorted(pool[c],key=lambda x:x['path']):
   if x['collection_group'] in groups:continue
   roster.append(x);groups.add(x['collection_group'])
   if len(groups)==2:break
 pp=ROOT/'training/reports/studio-lieder-v267-protocol.json';protocol=dict(parent_catalog_sha256=sha(cp.read_bytes()),revision=m.old.REV,roster=roster,selection='First24 candidate composers by SHA256 expand267 rank, at most2 distinct unseen collection groups each, first path per group. All old pilot collection groups excluded. No failed-score replacement or note-content ranking.',parser='v263 role and rights filter, v264 complete-measure ordinary spans and independent music21 pitch/onset/duration verification',training_admitted=False,models_loaded=False,optimizer_updates=0)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n')
 folder=ROOT/'training/research-archives/studio-lieder-v267';folder.mkdir(exist_ok=True);rows=[];events=[];source_blobs=[]
 for i,x in enumerate(roster):
  item=dict(source=i,**x,eligible=False)
  try:
   raw=m.old.gitblob(x['path']);assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==x['git_blob'];source_blobs.append((f'sources/{i:02}.mxl',raw));item['source_sha256']=sha(raw)
   role=m.old.inspect(raw);data=m.extract(raw,role['voice_part_id']);count=m.independent(raw,role['voice_part_id'],data['checks']);item.update(eligible=True,voice_part_id=role['voice_part_id'],independent_notes_checked=count,segments=len(data['segments']),witnesses=len(data['witnesses']));events.append(dict(source=i,**data))
  except (AssertionError,ValueError,KeyError) as e:item['reason']=str(e)
  rows.append(item);print(i,x['composer'],item.get('reason',item.get('independent_notes_checked')),flush=True)
 archive=folder/'source-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  for name,raw in source_blobs:
   inf=tarfile.TarInfo(name);inf.size=len(raw);inf.mtime=0;t.addfile(inf,io.BytesIO(raw))
 ep=folder/'events.json.gz';ep.write_bytes(gzip.compress(json.dumps(events,separators=(',',':')).encode(),mtime=0));coverage=Counter((str(w['notes'][-1]['meter']),w['kind']) for d in events for w in d['witnesses']);groups=defaultdict(set)
 for d in events:
  for w in d['witnesses']:groups[w['kind']].add(rows[d['source']]['collection_group'])
 result=dict(protocol_sha256=sha(pp.read_bytes()),archive_sha256=sha(archive.read_bytes()),events_sha256=sha(ep.read_bytes()),roster_scores=len(roster),results=rows,eligible_scores=sum(x['eligible'] for x in rows),independent_notes_checked=sum(x.get('independent_notes_checked',0) for x in rows),coverage=[dict(meter=k[0],kind=k[1],positions=v) for k,v in sorted(coverage.items())],supporting_collections={k:sorted(v) for k,v in groups.items()},models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,music_quality_verified=False,limits='Accompanied vocal source pilot, not instrumental gold. Same strict exclusions, no ties/navigation reconstruction. Source declaration CC0 does not clear all underlying compositions globally or prior weights. No canonical global dedup/runtime labels for expanded lines yet. No new heldout/fresh model evaluation.')
 rp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print('COMPLETE',result['roster_scores'],result['eligible_scores'],result['independent_notes_checked'],result['coverage'])
if __name__=='__main__':main()
