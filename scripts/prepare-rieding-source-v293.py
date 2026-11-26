"""Source-only new violin-main-part audit; no model calls or training admission."""
import gzip,hashlib,io,json,re,subprocess,sys,tarfile
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.source_repeat_markers import code_mask
REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';REPO=Path('/workspace/mutopia-v293');BIN=Path('/workspace/lilypond-stable-2243/lilypond-binaries/bin');DIR='ftp/RiedingO/O35/rieding_opus_35/rieding_opus_35-lys';NAMES=['header.ly','rieding_opus_35_violin.ly','rieding_opus_35_violin_score.ly']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 folder=ROOT/'training/research-archives/rieding-v293';folder.mkdir(exist_ok=True);work=Path('/workspace/rieding-v293');work.mkdir(exist_ok=True);source=work/'original';source.mkdir(exist_ok=True);converted=work/'converted';converted.mkdir(exist_ok=True)
 history=subprocess.run(['rg','-l','-i','Rieding|rieding_opus_35',str(ROOT/'training/reports'),str(ROOT/'training/source-candidates'),str(ROOT/'scripts')],capture_output=True,text=True);hits=[x for x in history.stdout.splitlines() if 'v293' not in x];assert not hits, hits
 protocol=dict(date='2026-11-26',repository='https://github.com/MutopiaProject/MutopiaProject',revision=REV,paths=[DIR+'/'+n for n in NAMES],group='RiedingO:Op35:all-movements-editions',split='reserved_source_candidate_NOT_training',role='Violin main part of violin-and-piano concerto, NOT unaccompanied-solo gold',source_license='Creative Commons Attribution 3.0',attribution='Oskar Rieding; engraving Michael Fischer v. Mollard; Mutopia-2011/09/11-1781; source Bosworth1909,plate13331',license_url='https://creativecommons.org/licenses/by/3.0/',selection='All3score roots in violin score fixed before compilation; same work remains one group. No model output selection.',limits='No earlier textual project identity hits in reports/source-candidates/scripts; not exhaustive alias/edition/content or Lakh pretraining clearance. Reserved candidate only, no training admission or commercial model clearance.',optimizer_updates=0,models_loaded=False,installed=False)
 (ROOT/'training/reports/rieding-v293-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');manifest=[]
 for name in NAMES:
  path=DIR+'/'+name;raw=subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+path]);p=source/name;p.write_bytes(raw);blob=subprocess.check_output(['git','-C',str(REPO),'rev-parse',REV+':'+path],text=True).strip();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==blob
  manifest.append(dict(path=path,sha256=sha(p),git_blob=blob));version=re.search(r'\\version\s+"([^"]+)"',raw.decode());version=version.group(1) if version else '2.14.2';res=subprocess.run([str(BIN/'convert-ly'),'--from='+version,str(p)],capture_output=True);(converted/(name+'.conversion.log')).write_bytes(res.stderr);assert res.returncode==0; (converted/name).write_bytes(res.stdout)
 assert 'Creative Commons Attribution 3.0' in (source/'header.ly').read_text();text=(converted/'rieding_opus_35_violin_score.ly').read_text();mask=code_mask((converted/'rieding_opus_35_violin.ly').read_text());assert not re.search(r'\\(?:grace|acciaccatura|appoggiatura|afterGrace)\b',mask),'Grace traversal not certified in this source-only pass';assert len(re.findall(r'\\score\s*\{',code_mask(text)))==3
 text=re.sub(r'(\\score\s*\{)',lambda m:m.group(1)+' \\unfoldRepeats ',text);compilefile=converted/'observed.ly';compilefile.write_text(text);log=converted/'compile.log'
 with log.open('w') as f:res=subprocess.run([str(BIN/'lilypond'),'-I',str(converted),'-dno-print-pages','-o',str(converted/'compiled'),str(compilefile)],stdout=f,stderr=subprocess.STDOUT)
 assert res.returncode==0,'Compilation failed; see archived log';midis=sorted(converted.glob('compiled*.midi'),key=lambda p:0 if p.stem=='compiled' else int(p.stem.split('-')[-1]));assert len(midis)==3
 results=[];payload=[]
 for i,path in enumerate(midis):
  row=dict(movement=i+1,midi_sha256=sha(path),eligible=False)
  try:
   d=read_monophonic_midi(path);assert len({p['program'] for p in d['programs']})==1;program=d['programs'][0]['program'];assert program==40;notes=d['notes'];tpb=d['ticks_per_quarter'];native=[];clock=F(0)
   for n in notes:
    start=F(n['onset_tick'],tpb)*F(3,4);end=F(n['onset_tick']+n['duration_tick'],tpb)*F(3,4);native.extend([dict(inst=41,pitch=n['pitch'],vel=n['velocity'],time=float(start-clock)),dict(inst=41,pitch=n['pitch'],vel=0,time=float(end-start))]);clock=end
   assert all(e['time']>=0 for e in native);repeat_exits=repeat_continues=0
   for j in range(2,len(notes)-1):
    if len({n['pitch'] for n in notes[j-2:j+1]})==1:
     if notes[j+1]['pitch']==notes[j]['pitch']:repeat_continues+=1
     else:repeat_exits+=1
   row.update(eligible=True,notes=len(notes),repeat3_exit=repeat_exits,repeat3_continue=repeat_continues,meters=d['meters'],program=program);payload.append(dict(movement=i+1,group=protocol['group'],source_performance=d,native_events_at80bpm=native))
  except (ValueError,AssertionError) as ex:row['rejection']=type(ex).__name__+': '+str(ex)
  results.append(row)
 cp=folder/'candidate-events.json.gz';cp.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0));archive=folder/'source-conversion-midi-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for base in (source,converted):
   for file in sorted(base.iterdir()):tar.add(file,arcname=str(file.relative_to(work)))
 out=dict(complete=True,manifest=manifest,source_archive_sha256=sha(archive),candidate_events_sha256=sha(cp),movements=results,total_eligible_notes=sum(d.get('notes',0) for d in results),scope='Compiler performance attacks/durations at source pitch, not symbol-level gold. Native timing reference80BPM, not authentic source tempo; rests and repeats retained. No flattening/polyphonic voice extraction or pitch correction. No native model invoked.',training_admitted=False,independent_final_holdout=False,models_loaded=False,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/rieding-v293-source.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
