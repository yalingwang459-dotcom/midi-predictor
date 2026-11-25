"""Conservative cross-bar source preflight; no training admission."""
import importlib.util,json,gzip,tarfile,hashlib,io,sys,tempfile
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('v263',ROOT/'scripts/prepare-studio-lieder-catalog-v263.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def extract(raw,pid):
 root=old.xml_root(raw);part=next(p for p in root.findall('part') if p.attrib['id']==pid)
 assert not part.findall('.//repeat') and not part.findall('.//ending'),'navigation score quarantined'
 assert not any(any(k in s.attrib for k in ('dacapo','dalsegno','tocoda','fine')) for s in part.findall('.//sound')),'navigation score quarantined'
 div=None;meter=None;transpose=0;segments=[];run=[];excluded=Counter();checks=[]
 def flush():
  nonlocal run
  if run:segments.append(run);run=[]
 for mi,measure in enumerate(part.findall('measure')):
  cursor=F(0);rows=[];bad=False
  for child in measure:
   if child.tag=='attributes':
    if child.find('divisions') is not None:div=int(child.findtext('divisions'));assert div>0
    if child.find('time') is not None:
     ts=child.find('time');assert ts.findtext('beats','').isdigit() and ts.findtext('beat-type','').isdigit(),'complex meter quarantined'
     if rows:bad=True
     new=(int(ts.findtext('beats')),int(ts.findtext('beat-type')))
     if meter!=new:flush()
     meter=new
    t=child.find('transpose')
    if t is not None:
     assert t.find('double') is None,'double transposition unsupported'
     if rows:bad=True
     transpose=int(t.findtext('chromatic','0'))+12*int(t.findtext('octave-change','0'));flush()
   elif child.tag in ('backup','forward'):bad=True
   elif child.tag=='note':
    assert div is not None and meter is not None,'missing divisions/meter'
    dur=F(child.findtext('duration','0'))/div;pitch=child.find('pitch');valid=True;midi=None
    if pitch is not None:
     step=pitch.findtext('step');alt=F(pitch.findtext('alter','0'))
     if step not in ('C','D','E','F','G','A','B') or alt.denominator!=1:valid=False
     else:midi=12*(int(pitch.findtext('octave'))+1)+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[step]+int(alt)+transpose
    else:valid=False
    if child.find('chord') is not None:bad=True
    if dur<=0 or child.find('grace') is not None or child.findall('tie') or child.findall('./notations/tied'):valid=False
    row=dict(measure_index=mi,measure_number=measure.attrib.get('number'),note_index=len(rows),onset=str(cursor),duration=str(dur),pitch=midi,meter=list(meter),valid=valid)
    rows.append(row)
    if child.find('chord') is None:cursor+=dur
  if meter is None or cursor!=F(meter[0]*4,meter[1]) or bad:
   excluded['incomplete_or_unsupported_measure']+=1;flush();continue
  for row in rows:
   if not row.pop('valid') or row['pitch'] is None or not 0<=row['pitch']<=127:flush();continue
   run.append(row);checks.append(row)
 flush();w=[]
 for segment in segments:
  for i in range(4,len(segment)):
   five=segment[i-4:i+1]
   if len({r['pitch'] for r in five[:4]})==1:
    w.append(dict(kind='repeat_continue' if five[-1]['pitch']==five[0]['pitch'] else 'repeat_exit',crosses_bar=len({r['measure_index'] for r in five})>1,notes=five))
 return dict(segments=segments,witnesses=w,excluded=dict(excluded),checks=checks)
def independent(raw,pid,rows):
 from music21 import converter,note,stream
 with tempfile.TemporaryDirectory() as temp:
  source=Path(temp)/'source.mxl';source.write_bytes(raw);score=converter.parse(str(source),forceSource=True)
 # Part order is preserved by MusicXML importer; IDs may be rewritten.
 xml=old.xml_root(raw);idx=[p.attrib['id'] for p in xml.findall('part')].index(pid)
 part=score.parts[idx].toSoundingPitch(inPlace=False);measures=list(part.getElementsByClass(stream.Measure));count=0
 for r in rows:
  found=[n for n in measures[r['measure_index']].recurse().notes if isinstance(n,note.Note) and F(n.getOffsetInHierarchy(measures[r['measure_index']]))==F(r['onset']) and F(n.duration.quarterLength)==F(r['duration']) and n.pitch.ps==r['pitch']]
  assert len(found)==1,('independent source mismatch',r)
  count+=1
 return count

def main():
 reportpath=ROOT/'training/reports/studio-crossbar-v264.json';assert not reportpath.exists(),'frozen result'
 protocol=dict(parent='studio-lieder-v263',pilot='Same frozen 19 score files; only previously eligible voices, no replacements',contract='Only complete ordinary measures joined; rests/ties/graces split segments; all navigation scores quarantined; no tie merging or performance traversal; independent music21 sounding-pitch/local-offset/duration check',training_admitted=False,optimizer_updates=0)
 (ROOT/'training/reports/studio-crossbar-v264-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 parent=json.loads((ROOT/'training/reports/studio-lieder-v263.json').read_text());out=[];events=[]
 with tarfile.open(ROOT/'training/research-archives/studio-lieder-v263/source-metadata-evidence.tar.gz') as t:
  for i,r in enumerate(parent['pilot_results']):
   item=dict(source=i,path=r['path'],eligible=False)
   if not r['eligible_voice']:item['reason']='v263 role quarantine: '+r['reason'];out.append(item);continue
   raw=t.extractfile(r['local_path']).read();assert old.sha(raw)==r['sha256']
   try:
    data=extract(raw,r['voice_part_id']);n=independent(raw,r['voice_part_id'],data['checks']);item.update(eligible=True,independent_notes_checked=n,segments=len(data['segments']),witnesses=len(data['witnesses']),crossbar_witnesses=sum(w['crosses_bar'] for w in data['witnesses']),excluded=data['excluded']);events.append(dict(source=i,**data))
   except (AssertionError,ValueError) as e:item['reason']=str(e)
   out.append(item);print(i,item,flush=True)
 dest=ROOT/'training/research-archives/studio-crossbar-v264';dest.mkdir(exist_ok=True)
 blob=gzip.compress(json.dumps(events,separators=(',',':')).encode(),mtime=0);(dest/'events.json.gz').write_bytes(blob)
 counts=Counter(w['kind'] for d in events for w in d['witnesses']);result=dict(protocol=protocol,results=out,counts=dict(counts),crossbar_witnesses=sum(w['crosses_bar'] for d in events for w in d['witnesses']),independent_notes_checked=sum(r.get('independent_notes_checked',0) for r in out),events_sha256=old.sha(blob),music_quality_verified=False,installed=False,limits='Conservative score-position preflight only; ties are boundaries, not reconstructed events. No global dedup, runtime codec alignment, model training or musicality verification.')
 reportpath.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print('COMPLETE',result['counts'],result['crossbar_witnesses'],result['independent_notes_checked'])
if __name__=='__main__':main()
