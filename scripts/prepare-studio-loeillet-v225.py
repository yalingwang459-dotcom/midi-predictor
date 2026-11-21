"""Original named flute part eligibility; reserved whole work, no model queries."""
import gzip,json,sys,subprocess,tarfile,hashlib
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history
REPO=Path('/tmp/mutopia-v205');REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';BASE='ftp/LoeilletJB/Op2No12/Op2No12-lys';STABLE=Path('/workspace/lilypond-stable-2243/lilypond-binaries/bin')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 folder=ROOT/'training/research-archives/studio-loeillet-v225';src=ROOT/'training/source-candidates/studio-loeillet-v225';run=ROOT/'training/runs/studio-loeillet-v225'
 for p in (folder,src,run):p.mkdir(exist_ok=True)
 pp=ROOT/'training/reports/studio-loeillet-v225-protocol.json';protocol=dict(date='2026-11-21',revision=REV,repository='https://github.com/MutopiaProject/MutopiaProject',directory=BASE,group='LoeilletJB:Op2No12:whole-work-all-editions',split='reserved_candidate',license='Creative Commons Attribution-ShareAlike 4.0',role='original_flute_part_of_accompanied_trio_NOT_unaccompanied_gold',movements=['01','02','03','04'],policy='Whole work reserved before compilation. Original named flute plus global settings, no highest-note extraction. Whole output excluded for overlap or nonzero meter events. No model, optimizer or vocabulary queries. Historical isolation audit pending; not called newly blind or commercially cleared weights.')
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REV
 paths=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',REV,BASE],text=True).splitlines();files=[]
 for path in paths:
  rel=Path(path).relative_to(BASE);p=src/rel;d=run/rel;p.parent.mkdir(parents=True,exist_ok=True);d.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+path]))
  if p.suffix in ('.ly','.ily'):
   result=subprocess.run([str(STABLE/'convert-ly'),'--from=2.18.2',str(p)],capture_output=True);(d.parent/(d.name+'.convert.log')).write_bytes(result.stderr);assert result.returncode==0;d.write_bytes(result.stdout)
  else:d.write_bytes(p.read_bytes())
  files.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),converted_path=str(d.relative_to(ROOT)),converted_sha256=sha(d)))
 assert protocol['license'] in (src/'common/mutopia-header.ily').read_text();rows=[];results=[]
 for mov in protocol['movements']:
  wrapper=run/mov/'flute-observation.ly';wrapper.write_text('\\version "2.24.3"\n\\include "../common/definitions.ily"\n\\include "music.ily"\n\\score { \\unfoldRepeats \\new Staff { \\global \\flute } \\midi {} }\n');log=wrapper.with_suffix('.log')
  with log.open('w') as out:result=subprocess.run([str(STABLE/'lilypond'),'-I',str(wrapper.parent),'-I',str(run/'common'),'-dno-print-pages','-o',str(wrapper.with_suffix('')),str(wrapper)],stdout=out,stderr=subprocess.STDOUT)
  item=dict(movement=mov,wrapper=str(wrapper.relative_to(ROOT)),wrapper_sha256=sha(wrapper),compiled=result.returncode==0,eligible=False)
  if result.returncode:results.append(item);continue
  midi=wrapper.with_suffix('.midi');item.update(midi=str(midi.relative_to(ROOT)),midi_sha256=sha(midi))
  try:
   r=read_monophonic_midi(midi);assert r['notes'];assert all(x['tick']==0 for x in r['meters']),'Nonzero meter events';meter=[r['meters'][-1]['numerator'],r['meters'][-1]['denominator']] if r['meters'] else [4,4];tpb=r['ticks_per_quarter'];notes=[dict(pitch=n['pitch'],start_beat=n['onset_tick']/tpb,duration_beats=(n['onset_tick']+n['duration_tick'])/tpb-n['onset_tick']/tpb,velocity=n['velocity']) for n in r['notes']];targets=[]
   for i,(a,b) in enumerate(zip(r['notes'],r['notes'][1:])):targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(Q(b['duration_tick'],tpb)),onset_delta_quarters=str(Q(b['onset_tick']-a['onset_tick'],tpb)),silence_quarters=str(Q(max(0,b['onset_tick']-a['onset_tick']-a['duration_tick']),tpb))))
   assert len(targets)>=16
   rows.append(dict(line='loeillet-op2no12:flute:'+mov,work=protocol['group'],group=protocol['group'],split='reserved_candidate',domain=protocol['role'],source_edition_license=protocol['license'],meter=meter,source_MIDI_sha256=sha(midi),notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False));item.update(eligible=True,notes=len(notes),targets=len(targets))
  except (ValueError,AssertionError) as e:item['reason']=str(e)
  results.append(item)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));archive=folder/'source-and-compiler-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for base in (src,run):
   for path in sorted(base.rglob('*')):
    if path.is_file():tar.add(path,arcname=str(path.relative_to(ROOT)))
  tar.add(pp,arcname=pp.name)
 report=dict(complete=True,protocol_sha256=sha(pp),files=files,results=results,candidate_sha256=sha(cp),archive_sha256=sha(archive),eligible_lines=len(rows),eligible_queries=sum(len(x['targets']) for x in rows),independent_work_groups=1,models_loaded=False,optimizer_updates=0,training_ready=False,music_quality_verified=False);(ROOT/'training/reports/studio-loeillet-v225.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(results))
if __name__=='__main__':main()
