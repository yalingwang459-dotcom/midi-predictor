"""Read-only historical JSON/JSONL source-name and relative-pitch overlap screen."""
import gzip,json,re,sys,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
def intervals(p):return tuple(b-a for a,b in zip(p,p[1:]))
def main():
 rows=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));needles={n:{} for n in (8,16)}
 for row in rows:
  p=[x['pitch'] for x in row['notes']];d=intervals(p)
  for n in needles:
   for i in range(len(d)-n+1):needles[n].setdefault(d[i:i+n],[]).append(dict(line=row['line'],source_offset=i))
 pp=ROOT/'training/reports/studio-source-lineage-v226-protocol.json';files=[]
 for path in sorted((ROOT/'training').rglob('*')):
  rel=str(path.relative_to(ROOT))
  if not path.is_file() or any(x in rel for x in ('v224','v225','v226')):continue
  if rel.startswith('training/runs/'):continue
  if path.name.endswith(('.json','.jsonl','.json.gz','.jsonl.gz','.tar.gz')):files.append(dict(path=rel,bytes=path.stat().st_size,sha256=sha(path.read_bytes())))
 if pp.exists():files=json.loads(pp.read_text())['files']
 protocol=dict(date='2026-11-21',candidate_sha256=sha((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()),files=files,group='LoeilletJB:Op2No12:whole-work-all-editions',design='Frozen inventory of historical training-directory JSON/JSONL and their gzip/tar containers, excluding current source audits v224/225/226and temporary compiler runs. Search Loeillet/Op2No12names plus contiguous pitch-interval8/16windows (transposition invariant, rhythm ignored) in recognized note arrays. Include source and generated traces; matches do NOT by themselves prove training exposure. No models loaded, no optimizer or admission. Binary weights and MIDI/LilyPond are outside this pass. Limit each decoded artifact to32MiB; record skips and schema limits.',optimizer_updates=0)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 scanned=[];skipped=[];hits=[];names=[];recognized=0
 def scan(label,data):
  nonlocal recognized
  if len(data)>32*1024*1024:skipped.append(dict(path=label,reason='decoded_size_over32MiB'));return
  try:text=data.decode('utf-8-sig')
  except UnicodeError:skipped.append(dict(path=label,reason='not_utf8'));return
  if re.search(r'loeillet|op2no12',text,re.I):names.append(label)
  try:obj=[json.loads(s) for s in text.splitlines() if s.strip()] if '.jsonl' in label else json.loads(text)
  except (ValueError,RecursionError) as e:skipped.append(dict(path=label,reason=type(e).__name__));return
  counts={8:0,16:0};examples=[];seqcount=0
  def sequence(p,where):
   nonlocal seqcount
   if len(p)<9:return
   seqcount+=1;d=intervals(p)
   for n in needles:
    for i in range(len(d)-n+1):
     target=needles[n].get(d[i:i+n])
     if target:
      counts[n]+=1
      if len(examples)<12:examples.append(dict(intervals=n,object=where,offset=i,candidate_matches=target[:4]))
  def walk(x,where='root'):
   if isinstance(x,dict):
    if isinstance(x.get('observed'),list) and isinstance(x.get('target'),dict):walk(x['observed']+[x['target']],where+'.observed_plus_target')
    for key,value in x.items():
     if key=='pitches' and isinstance(value,list) and value and all(type(p) is int and 0<=p<=127 for p in value):sequence(value,where+'.pitches')
     else:walk(value,where+'.'+key)
   elif isinstance(x,list):
    if x and all(isinstance(e,dict) and ('pitch' in e or 'pitch_midi' in e) for e in x):
     segment=[]
     for e in x:
      p=e.get('pitch',e.get('pitch_midi'))
      if type(p) is int and 0<=p<=127:segment.append(p)
      else:sequence(segment,where);segment=[]
     sequence(segment,where)
    else:
     for i,e in enumerate(x):walk(e,where+f'[{i}]')
  walk(obj);recognized+=seqcount;scanned.append(dict(path=label,sha256=sha(data),recognized_sequences=seqcount))
  if any(counts.values()):hits.append(dict(path=label,window_match_counts=counts,examples=examples))
 for item in files:
  path=ROOT/item['path'];data=path.read_bytes();assert sha(data)==item['sha256']
  if path.name.endswith('.tar.gz'):
   try:
    with tarfile.open(path) as tar:
     for member in tar:
      if member.isfile() and member.name.endswith(('.json','.jsonl','.json.gz','.jsonl.gz')):
       if member.size>32*1024*1024:skipped.append(dict(path=item['path']+'::'+member.name,reason='member_size_over32MiB'));continue
       content=tar.extractfile(member).read();content=gzip.decompress(content) if member.name.endswith('.gz') else content;scan(item['path']+'::'+member.name,content)
   except (ValueError,tarfile.TarError,OSError) as e:skipped.append(dict(path=item['path'],reason=type(e).__name__))
  else:
   try:scan(item['path'],gzip.decompress(data) if path.name.endswith('.gz') else data)
   except (ValueError,OSError) as e:skipped.append(dict(path=item['path'],reason=type(e).__name__))
  if len(scanned)%100==0:print('SCANNED',len(scanned),flush=True)
 report=dict(complete=True,protocol_sha256=sha(pp.read_bytes()),inventory_files=len(files),parsed_artifacts=len(scanned),recognized_sequences=recognized,scanned=scanned,skipped=skipped,named_source_hits=names,pitch_interval_window_hits=hits,optimizer_updates=0,models_loaded=False,training_admitted=False,fresh_blind_certified=False,limitations='Pitch-only patterns can be common motifs; 8/16is diagnostic not aesthetic/legal threshold. Generated traces and duplicate archives are correlated, not independent evidence. Rest/unknown-pitch breaks split segments. Positional numeric event arrays and unrecognized schemas not decoded. No binary model, score text or MIDI lineage proof. Null result cannot prove absence of historical exposure; all candidates remain reserved.')
 (ROOT/'training/reports/studio-source-lineage-v226.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',len(scanned),'artifacts',len(hits),'artifacts with pattern hits',len(names),'name hits',len(skipped),'skips',flush=True)
if __name__=='__main__':main()
