"""CC0 score-only catalogue and conservative local coverage witnesses, no training."""
import json,subprocess,hashlib,gzip,tarfile,unicodedata,re,io,zipfile,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
import xml.etree.ElementTree as ET
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
REV='38c5db510224d9facdc4b08d741fc788cfb58ea8';REPO=Path('/tmp/openscore-lieder-v263')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def norm(text):return ''.join(c for c in unicodedata.normalize('NFKD',text).casefold() if c.isalnum())
def surname(name):return norm(name.split(',')[0])
def gitblob(path):return subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+path])
def tree():
 out=[]
 for entry in subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','-z',REV,'scores']).split(b'\0'):
  if not entry:continue
  info,path=entry.split(b'\t',1);mode,kind,obj=info.decode().split();path=path.decode('utf-8')
  if path.endswith('.mxl'):out.append(dict(path=path,git_blob=obj,bytes=None))
 return out

def xml_root(blob):
 if blob.startswith(b'PK'):
  with zipfile.ZipFile(io.BytesIO(blob)) as z:
   c=ET.fromstring(z.read('META-INF/container.xml'));names=[x.attrib['full-path'] for x in c.iter() if x.tag.rsplit('}',1)[-1]=='rootfile'];assert len(names)==1,'Ambiguous MusicXML container';assert z.getinfo(names[0]).file_size<=16*1024**2,'Expanded XML too large';blob=z.read(names[0])
 root=ET.fromstring(blob)
 for e in root.iter():e.tag=e.tag.rsplit('}',1)[-1]
 assert root.tag=='score-partwise','Only partwise MusicXML reviewed';return root

def inspect(blob):
 root=xml_root(blob);rights=[x.text or '' for x in root.findall('./identification/rights')];assert not any(any(s in x.casefold() for s in ('noncommercial','by-nc','all rights reserved')) for x in rights),'Per-file rights need separate review'
 names={p.attrib['id']:' '.join((p.findtext('part-name') or '',p.findtext('part-abbreviation') or '')) for p in root.findall('./part-list/score-part')};parts=root.findall('part');lyric_parts=[p for p in parts if p.findall('.//lyric')];assert len(lyric_parts)==1,'Need exactly one lyric-bearing part; no duet selection';part=lyric_parts[0];pid=part.attrib['id'];name=names.get(pid,'');assert not any(x in name.casefold() for x in ('piano','klavier','harp','organ')),'Lyric-bearing keyboard part not a solo voice';assert any(x in name.casefold() for x in ('voice','vocal','sopran','tenor','alto','bass','bariton','singstimme','gesang','chant','canto','voix')),'Vocal role not explicit in part name';voices={x.text for x in part.findall('.//voice') if x.text};staves={x.text for x in part.findall('.//staff') if x.text};assert len(voices)<=1 and len(staves)<=1,'Multiple voices/staves: no flattening';assert len(parts)>=2,'Accompaniment context must be explicit, domain remains accompanied voice'
 div=None;meter=None;witnesses=[];exclusions=Counter();pitched=0;ordinary=0
 for mi,measure in enumerate(part.findall('measure')):
  cursor=Q(0);last_start=Q(0);rows=[];unsupported=False
  if measure.findall('.//repeat') or measure.findall('.//ending') or any(any(k in s.attrib for k in ('dacapo','dalsegno','tocoda','fine')) for s in measure.findall('.//sound')):unsupported=True;exclusions['navigation_measure']+=1
  for child in measure:
   if child.tag=='attributes':
    value=child.findtext('divisions')
    if value:div=int(value)
    ts=child.find('time')
    if ts is not None:
     beats=ts.findtext('beats');den=ts.findtext('beat-type')
     if rows:unsupported=True;exclusions['midmeasure_time_change']+=1
     meter=[int(beats),int(den)] if beats and beats.isdigit() and den and den.isdigit() else None
   elif child.tag in ('backup','forward'):
    if not div:unsupported=True;continue
    duration=Q(child.findtext('duration','0'))/div;cursor+=duration if child.tag=='forward' else -duration
    if cursor<0:unsupported=True
   elif child.tag=='note':
    idx=len(rows);chord=child.find('chord') is not None;start=last_start if chord else cursor;duration=Q(child.findtext('duration','0'))/div if div else Q(0);pitch=child.find('pitch');midi=None
    if pitch is not None:
     pitched+=1;step=pitch.findtext('step');octave=pitch.findtext('octave');alter=Q(pitch.findtext('alter','0'))
     if step is not None and step in 'CDEFGAB' and octave is not None and alter.denominator==1:midi=12*(int(octave)+1)+{'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[step]+int(alter)
    tied=bool(child.findall('tie') or child.findall('./notations/tied'));valid=midi is not None and 0<=midi<=127 and duration>0 and child.find('grace') is None and not tied and not chord and meter is not None and meter[1] in (2,4,8,16) and 1<=meter[0]<=16
    rows.append(dict(source_note_index=idx,onset=start,duration=duration,pitch=midi,valid=valid,meter=list(meter) if meter else None,chord=chord))
    if not chord:cursor+=duration;last_start=start
  # Exclude every simultaneous/overlapping member, including first chord head.
  for i,a in enumerate(rows):
   if a['pitch'] is None:continue
   for j,b in enumerate(rows):
    if j<=i or b['pitch'] is None:continue
    if a['onset']==b['onset'] or a['onset']<b['onset']+b['duration'] and b['onset']<a['onset']+a['duration']:a['valid']=b['valid']=False
  if unsupported:continue
  window=[]
  for row in rows:
   if not row['valid']:window=[];continue
   ordinary+=1
   if window and (row['onset']!=window[-1]['onset']+window[-1]['duration'] or row['meter']!=window[-1]['meter']):window=[]
   window.append(row)
   if len(window)>5:window=window[-5:]
   if len(window)==5 and len({x['pitch'] for x in window[:4]})==1:
    witnesses.append(dict(measure_index=mi,measure_number=measure.attrib.get('number'),source_note_indices=[x['source_note_index'] for x in window],meter=row['meter'],kind='repeat_continue' if row['pitch']==window[0]['pitch'] else 'repeat_exit',pitches=[x['pitch'] for x in window],onsets=[str(x['onset']) for x in window],durations=[str(x['duration']) for x in window]))
 return dict(voice_part_id=pid,voice_part_name=name,score_parts=len(parts),raw_voice_pitched_notes=pitched,eligible_within_measure_ordinary_notes=ordinary,voice_measures=len(part.findall('measure')),measure_exclusions=dict(exclusions),file_rights=rights,witnesses=witnesses)

def main():
 if (ROOT/'training/reports/studio-lieder-v263.json').exists():raise SystemExit("Completed evidence is frozen; use verifier or a new version.")
 folder=ROOT/'training/research-archives/studio-lieder-v263';folder.mkdir(exist_ok=True);rawdir=ROOT/'training/source-candidates/studio-lieder-v263';rawdir.mkdir(exist_ok=True);assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REV
 metadata={p:gitblob(p) for p in ('LICENSE.txt','README.md','data/scores.yaml','data/composers.yaml')};assert b'CC0 1.0 Universal' in metadata['LICENSE.txt'];legacy_path=ROOT/'training/reports/human-harmony-inventory.json';legacy=json.loads(legacy_path.read_text());blocked={surname(x['work'].split('/')[0]) for x in legacy['works']};blocked.update({'mozart','schubert','grieg','telemann','boismortier','bach','foster','quantz','kopprasch','anonymous','traditional','mendelssohn'});catalog=[]
 for item in tree():
  path=Path(item['path']);composer=path.parts[1];set_name=path.parts[2];work_dir=str(path.parent);family=surname(composer);split='excluded_legacy_or_protected_composer' if family in blocked else ('reserved_source_candidate_NOT_fresh_certified' if int(sha(('midi263|'+family).encode())[:8],16)%5==0 else 'train_source_candidate_NOT_admitted');group=composer+'/'+set_name if set_name!='_' else work_dir[len('scores/'):];catalog.append(dict(**item,composer=composer,composer_family=family,collection_group=group,work_directory=work_dir,split=split))
 eligible=defaultdict(list)
 for x in catalog:
  if x['split']=='train_source_candidate_NOT_admitted':eligible[x['composer']].append(x)
 composers=sorted(eligible,key=lambda c:sha(('pilot263|'+c).encode()))[:12];pilot=[]
 for c in composers:
  chosen=set()
  for x in sorted(eligible[c],key=lambda x:x['path']):
   if x['collection_group'] in chosen:continue
   chosen.add(x['collection_group']);pilot.append(x)
   if len(chosen)==2:break
 pp=ROOT/'training/reports/studio-lieder-v263-protocol.json';p=dict(date='2026-11-25',repository='https://github.com/OpenScore/Lieder',revision=REV,license_declaration='CC0-1.0 per pinned project LICENSE',metadata_sha256={k:sha(v) for k,v in metadata.items()},legacy_inventory_sha256=sha(legacy_path.read_bytes()),blocked_composer_families=sorted(blocked),pilot=pilot,split_rule='Exclude all legacy human-harmony inventory composer surnames (all statuses), current/protected composer families; Hensel/Mendelssohn alias conservatively blocked. Composer-family hash midi263mod5 reserves onefold, otherfolds candidates. Entire set/work groups stay together. Splits within NEWcatalog only; no global composer-unseen/fresh-blind certification. Read only selected TRAINcandidate scores, no reserved score contents.',pilot_rule='First12candidate composers by SHA256pilot263rank, up to2distinct collection/work groups each, firstpath pergroup. Freeze before opening note content/model responses. All selected results retained, never replace poor coverage/parse failures.',domain='ACCOMPANIED_VOCAL_MELODY_with_explicit_single_lyric_bearing_nonkeyboard_voice_NOT_unaccompanied_instrumental_gold',coverage_contract='Within-measure LOWERBOUNDwitnesses only:5touching ordinary notes, first4samepitch thenactualsource successor. No crossbar joins, tie/grace/chord/overlap/rest skipping, multiVoice flattening or invented successors. All overlapping/simultaneous members invalid, including first chordhead. Navigation measures excluded. Full pitch/tie/traversal/phase/runtime codec and lineage checks remain required before any MIDItraining admission. Lyrics and human harmonic analyses are NOTtraining targets.',models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
 results=[];witnesses=[]
 for i,x in enumerate(pilot):
  raw=gitblob(x['path']);assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==x['git_blob'];dest=rawdir/f'pilot-{i:02}.mxl';dest.write_bytes(raw);row=dict(**x,local_path=str(dest.relative_to(ROOT)),sha256=sha(raw),eligible_voice=False)
  try:
   data=inspect(raw);ws=data.pop('witnesses');row.update(eligible_voice=True,**data,repeat_witnesses=len(ws),repeat_exit=sum(w['kind']=='repeat_exit' for w in ws),repeat_continue=sum(w['kind']=='repeat_continue' for w in ws));witnesses.extend(dict(source=i,**w) for w in ws)
  except (AssertionError,ValueError,ET.ParseError,KeyError,zipfile.BadZipFile) as e:row['reason']=str(e) or type(e).__name__
  results.append(row);print(i,x['composer'],x['path'],row.get('repeat_witnesses',row.get('reason')),flush=True)
 cat=folder/'catalog.json.gz';cat.write_bytes(gzip.compress(json.dumps(catalog,ensure_ascii=False,separators=(',',':')).encode(),mtime=0));wp=folder/'within-measure-witnesses.json.gz';wp.write_bytes(gzip.compress(json.dumps(witnesses,separators=(',',':')).encode(),mtime=0))
 for name,raw in metadata.items():dest=rawdir/Path(name).name;dest.write_bytes(raw)
 archive=folder/'source-metadata-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for file in sorted(rawdir.iterdir()):f.add(file,arcname=str(file.relative_to(ROOT)))
 counts=Counter((str(w['meter']),w['kind']) for w in witnesses);out=dict(complete=True,protocol_sha256=sha(pp.read_bytes()),catalog_sha256=sha(cat.read_bytes()),witnesses_sha256=sha(wp.read_bytes()),archive_sha256=sha(archive.read_bytes()),score_files=len(catalog),composer_names=len({x['composer'] for x in catalog}),split_counts=dict(Counter(x['split'] for x in catalog)),pilot_scores=len(pilot),pilot_composers=len(composers),eligible_voice_scores=sum(x['eligible_voice'] for x in results),pilot_results=results,coverage=[dict(meter=m,kind=k,positions=n) for (m,k),n in sorted(counts.items())],total_witnesses=len(witnesses),limits='Catalogue/voice/lower-bound coverage only. Not a converted next-note training set, no full-source attack/tie/navigation/phase certification, dedup/legacy lineage or aesthetic/transfer approval. Voice with accompaniment must not be called standalone instrumental music. Source CC0does not change older mixed-weight licenses.',models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-lieder-v263.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print('COMPLETE',len(catalog),len(pilot),len(witnesses),flush=True)
if __name__=='__main__':main()
