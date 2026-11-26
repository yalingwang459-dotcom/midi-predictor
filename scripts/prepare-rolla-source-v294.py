"""Finite source-only audit of all four available Rolla viola duo directories."""
import gzip,hashlib,json,re,subprocess,sys,tarfile
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.source_repeat_markers import code_mask
REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';REPO=Path('/workspace/mutopia-v293');BIN=Path('/workspace/lilypond-stable-2243/lilypond-binaries/bin')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 paths=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',REV,'ftp/RollaA'],text=True).splitlines();files=[p for p in paths if p.endswith('.ly')];directories=sorted({str(Path(p).parent) for p in files});assert len(directories)==4
 roster=[]
 for directory in directories:
  roots=sorted(p for p in files if str(Path(p).parent)==directory and re.search(r'(?<!notes)_vla[12]\.ly$',p));assert len(roots)==2;roster.append(dict(directory=directory,roots=roots,group='RollaA:6-duos:complete-all-editions' if '/6_duos_' in directory else 'RollaA:Torinesi:complete-all-editions'))
 history=subprocess.run(['rg','-l','-i','RollaA|rolla_6duos|Torinesi',str(ROOT/'training/reports'),str(ROOT/'training/source-candidates'),str(ROOT/'scripts')],capture_output=True,text=True);hits=[p for p in history.stdout.splitlines() if 'v294' not in p];assert not hits,hits
 protocol=dict(date='2026-11-26',repository='https://github.com/MutopiaProject/MutopiaProject',revision=REV,roster=roster,role='Source-defined viola1/viola2 ensemble parts, NOT unaccompanied solo gold',group_policy='Allavailable roots/outputs in each complete collection reserved together; no split by part, movement or number. Candidates only; no model selection/training admission.',selection='All4available directories, both explicit part score roots fixed before compiler outcomes. Compiler performance onsets/durations, including explicit repeated traversal; no symbol-level grace/tie gold claim.',rights='Require Public Domain declaration in each original header; preserve attribution. No new NC material or assertion of pretrained weight commercial clearance.',scope='Finite textual name/path exclusion, not exhaustive aliases/near-duplicate/Lakh clearance.',models_loaded=False,optimizer_updates=0,installed=False)
 folder=ROOT/'training/research-archives/rolla-v294';folder.mkdir(exist_ok=True);work=Path('/workspace/rolla-v294');work.mkdir(exist_ok=True);(ROOT/'training/reports/rolla-v294-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');manifest=[];outputs=[];payload=[]
 for di,spec in enumerate(roster):
  wd=work/str(di);original=wd/'original';converted=wd/'converted';original.mkdir(parents=True,exist_ok=True);converted.mkdir(exist_ok=True)
  localfiles=[p for p in files if str(Path(p).parent)==spec['directory']]
  for path in localfiles:
   raw=subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+path]);name=Path(path).name;p=original/name;p.write_bytes(raw);blob=subprocess.check_output(['git','-C',str(REPO),'rev-parse',REV+':'+path],text=True).strip();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==blob;manifest.append(dict(path=path,directory_index=di,sha256=sha(p),git_blob=blob));v=re.search(r'\\version\s+"([^"]+)"',raw.decode());version=v.group(1) if v else '2.16.1';r=subprocess.run([str(BIN/'convert-ly'),'--from='+version,str(p)],capture_output=True);(converted/(name+'.conversion.log')).write_bytes(r.stderr);assert r.returncode==0;(converted/name).write_bytes(r.stdout)
  headers=list(original.glob('*header.ly'));assert len(headers)==1 and 'Public Domain' in headers[0].read_text()
  for part,rootpath in enumerate(spec['roots'],1):
   name=Path(rootpath).name;text=(converted/name).read_text();roots=len(re.findall(r'\\score\s*\{',code_mask(text)));assert roots>0;text=re.sub(r'(\\score\s*\{)',lambda m:m.group(1)+' \\unfoldRepeats ',text);entry=converted/f'compiled-part{part}.ly';entry.write_text(text);log=converted/f'part{part}.log'
   with log.open('w') as f:r=subprocess.run([str(BIN/'lilypond'),'-I',str(converted),'-dno-print-pages','-o',str(converted/f'part{part}'),str(entry)],stdout=f,stderr=subprocess.STDOUT)
   if r.returncode:
    outputs.append(dict(directory=di,part=part,eligible=False,rejection='Compiler nonzero',log_sha256=sha(log)));continue
   midis=sorted(converted.glob(f'part{part}*.midi'),key=lambda p:0 if p.stem==f'part{part}' else int(p.stem.split('-')[-1]));assert len(midis)==roots
   for movement,path in enumerate(midis,1):
    row=dict(directory=di,part=part,movement=movement,group=spec['group'],eligible=False,midi_file=str(path.relative_to(work)),midi_sha256=sha(path))
    try:
     d=read_monophonic_midi(path);assert len({p['program'] for p in d['programs']})==1;program=d['programs'][0]['program'];assert program==41,program;events=[];clock=F(0);tpb=d['ticks_per_quarter']
     for n in d['notes']:
      start=F(n['onset_tick'],tpb)*F(3,4);end=F(n['onset_tick']+n['duration_tick'],tpb)*F(3,4);events.extend([dict(inst=42,pitch=n['pitch'],vel=n['velocity'],time=float(start-clock)),dict(inst=42,pitch=n['pitch'],vel=0,time=float(end-start))]);clock=end
     assert all(e['time']>=0 for e in events);ps=[n['pitch'] for n in d['notes']];continued=exits=0
     for j in range(2,len(ps)-1):
      if len(set(ps[j-2:j+1]))==1:
       if ps[j+1]==ps[j]:continued+=1
       else:exits+=1
     row.update(eligible=True,notes=len(ps),repeat3_continue=continued,repeat3_exit=exits);payload.append(dict(directory=di,part=part,movement=movement,group=spec['group'],source_performance=d,native_events_at80bpm=events))
    except (ValueError,AssertionError) as ex:row['rejection']=type(ex).__name__+': '+str(ex)
    outputs.append(row)
 cp=folder/'candidate-events.json.gz';cp.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0));archive=folder/'source-compiler-midi-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for p in sorted(work.rglob('*')):
   if p.is_file():tar.add(p,arcname=str(p.relative_to(work)))
 out=dict(complete=True,manifest=manifest,outputs=outputs,eligible_outputs=sum(x['eligible'] for x in outputs),eligible_notes=sum(x.get('notes',0) for x in outputs),repeat3_continue=sum(x.get('repeat3_continue',0) for x in outputs),repeat3_exit=sum(x.get('repeat3_exit',0) for x in outputs),archive_sha256=sha(archive),candidate_events_sha256=sha(cp),scope='Compiler performance notes at source pitch, reference80BPM native clocks not authentic tempi. Whole polyphonic outputs rejected; no flattening, highest-note picking, shortening or grace repair. Both parts/collections remain reserved together.',training_admitted=False,independent_final_holdout=False,models_loaded=False,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/rolla-v294-source.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='manifest'},indent=2))
if __name__=='__main__':main()
