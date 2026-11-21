#!/usr/bin/env python3
"""Source-only repertoire eligibility audit; no weights loaded or optimization."""
import gzip,hashlib,json,re,subprocess,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond,mido
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history
from training.source_repeat_markers import code_mask
STABLE=Path('/workspace/lilypond-stable-2243/lilypond-binaries/bin')
REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';REPO=Path('/tmp/mutopia-v205')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def equal(a,b):
 a=mido.MidiFile(a);b=mido.MidiFile(b);return a.ticks_per_beat==b.ticks_per_beat and [[x.dict() for x in t] for t in a.tracks]==[[x.dict() for x in t] for t in b.tracks]

def compile_source(text,path,includes):
 path.write_text(text);out=path.with_suffix('');log=path.with_suffix('.log')
 with log.open('w') as f:r=subprocess.run([str(STABLE/'lilypond'),'-I',str(includes.resolve()),'-dno-print-pages','-o',str(out.resolve()),str(path.resolve())],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError('Compilation failed: '+str(log))
 return sorted(path.parent.glob(path.stem+'*.midi'))

def main():
 existing=ROOT/'training/reports/studio-paganini-v224.json'
 if existing.exists() and json.loads(existing.read_text()).get('complete'):print('Already complete;0 new sources or optimizer updates');return
 assert '2.24.3' in subprocess.check_output([str(STABLE/'lilypond'),'--version'],text=True)
 assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REV
 folder=ROOT/'training/research-archives/studio-paganini-v224';folder.mkdir(exist_ok=True);sources=ROOT/'training/source-candidates/studio-paganini-v224';sources.mkdir(exist_ok=True);run=ROOT/'training/runs/studio-paganini-v224';run.mkdir(exist_ok=True)
 specs=[dict(slug=f'paganini-caprice-{n}',group='PaganiniN:Op1:complete-collection-all-editions',composer='PaganiniN',split='reserved_candidate',role='unaccompanied_virtuosic_violin_caprice_not_aesthetic_gold',license='Creative Commons Attribution-ShareAlike 3.0',path=f'ftp/PaganiniN/O1/Caprice_{n}/Caprice_{n}-lys/Caprice_{n}.ly') for n in (1,2,3)]
 protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups']);assert not {s['group'] for s in specs}&protected
 protocol=dict(date='2026-11-20',revision=REV,repository='https://github.com/MutopiaProject/MutopiaProject',sources=specs,protected_existing_groups=sorted(protected),policy='Roster and whole-collection split frozen before compiling or loading model outputs. All Paganini Op1caprices, movements, editions and transpositions reserved as ONE collection. Three available score files examined, no claim that all24were acquired. Not training admitted. Historical source-name search found no candidate match but exhaustive lineage/duplicate audit is required before calling it newly blind. Eligibility audit only; no automatic training admission or music-quality certification. Preserve license/attribution and original files, do not claim share-alike editions are Public Domain or commercially cleared model weights. Fixed-meter complete monophonic compiler MIDI only, no highest-note selection, truncation or deleted meter events. Unfold explicit source repeats in score roots, no invented notes. Virtuosic solo caprices are a technical distribution shift, not a substitute for heldout aesthetic listening or broad-style coverage.')
 pp=ROOT/'training/reports/studio-paganini-v224-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 candidates=[];reports=[];witnesses=[]
 for spec in specs:
  src=sources/spec['slug'];src.mkdir(exist_ok=True);workdir=run/spec['slug'];workdir.mkdir(exist_ok=True);directory=str(Path(spec['path']).parent);entry=Path(spec['path']).name;pending=[entry];seen=set();files=[];version=None
  while pending:
   name=pending.pop(0)
   if name in seen or name in ('english.ly','deutsch.ly','italiano.ly','nederlands.ly'):continue
   if Path(name).name!=name:raise ValueError('Only local include files admitted')
   seen.add(name);raw=subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+directory+'/'+name]);p=src/name;p.write_bytes(raw);text=raw.decode('utf-8-sig');match=re.search(r'\\version\s+"([^"]+)"',text)
   if version is None:assert match;version=match.group(1)
   converted=workdir/name;res=subprocess.run([str(STABLE/'convert-ly'),'--from='+(match.group(1) if match else version),str(p.resolve())],capture_output=True);(workdir/(name+'.convert.log')).write_bytes(res.stderr)
   if res.returncode:raise RuntimeError('Conversion failed '+name)
   converted.write_bytes(res.stdout);files.append(dict(repository_path=directory+'/'+name,local_path=str(p.relative_to(ROOT)),source_sha256=sha(p),converted_sha256=sha(converted)));pending.extend(re.findall(r'\\include\s+"([^"]+)"',text))
  text=(workdir/entry).read_text();original=(src/entry).read_text();assert spec['license'] in original
  masked=code_mask(text);roots=list(re.finditer(r'\\score\s*\{',masked));assert roots
  for match in reversed(roots):text=text[:match.end()]+' \\unfoldRepeats '+text[match.end():]
  baseline=compile_source(text,workdir/'baseline.ly',workdir)
  # An empty read-only engraver attached to every Voice must not alter MIDI.
  observer='\n\\layout { \\context { \\Voice \\consists #(lambda (context) (make-engraver)) } }\n'
  observed=compile_source(text+observer,workdir/'observed.ly',workdir);assert len(baseline)==len(observed) and all(equal(a,b) for a,b in zip(baseline,observed))
  results=[]
  for index,path in enumerate(baseline):
   item=dict(file=str(path.relative_to(ROOT)),sha256=sha(path),source_score_output=index,eligible=False)
   try:
    r=read_monophonic_midi(path);assert r['notes'];meters=r['meters'];assert all(e['tick']==0 for e in meters),'Nonzero meter event retained: complete line excluded'
    meter=[meters[-1]['numerator'],meters[-1]['denominator']] if meters else [4,4];tpb=r['ticks_per_quarter'];notes=[dict(pitch=n['pitch'],start_beat=n['onset_tick']/tpb,duration_beats=(n['onset_tick']+n['duration_tick'])/tpb-n['onset_tick']/tpb,velocity=n['velocity']) for n in r['notes']];history=midi_note_history(notes,meter);targets=[]
    for i,(a,b) in enumerate(zip(r['notes'],r['notes'][1:])):targets.append(dict(source_current_index=i,source_target_index=i+1,pitch_interval=b['pitch']-a['pitch'],pitch=b['pitch'],role='note_attack',duration_quarters=str(Q(b['duration_tick'],tpb)),onset_delta_quarters=str(Q(b['onset_tick']-a['onset_tick'],tpb)),silence_quarters=str(Q(max(0,b['onset_tick']-a['onset_tick']-a['duration_tick']),tpb))))
    assert len(targets)>=16,'Fewer than16real successors'
    for i in sorted(set((0,min(3,len(targets)-1),len(targets)-1))):
     for length in (1,4,16,32):
      window,_=runtime_window_notes(notes,i,length,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,meter)
    line=dict(line=spec['slug']+':'+path.stem,work=spec['group']+':score-output:'+str(index),group=spec['group'],split=spec['split'],domain=spec['role'],source_edition_license=spec['license'],meter=meter,source_MIDI_sha256=sha(path),notes=notes,history=history,targets=targets,training_ready=False);candidates.append(line);item.update(eligible=True,notes=len(notes),targets=len(targets),meter=meter);witnesses.append(path)
   except (ValueError,AssertionError) as error:item['reason']=str(error) or type(error).__name__
   results.append(item)
  reports.append(dict(**spec,files=files,score_roots_unfolded=len(roots),compiler_outputs=len(baseline),empty_observer_MIDI_identity_pairs=len(baseline),results=results));print(spec['slug'],'outputs',len(results),'eligible',sum(x['eligible'] for x in results),flush=True)
 blob=gzip.compress(json.dumps(candidates,separators=(',',':')).encode(),mtime=0);cp=folder/'candidates.json.gz';cp.write_bytes(blob)
 archive=folder/'source-and-compiler-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for base in (sources,run):
   for p in sorted(base.rglob('*')):
    if p.is_file():tar.add(p,arcname=str(p.relative_to(ROOT)))
  tar.add(pp,arcname=pp.name)
 report=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),archive_sha256=sha(archive),sources=reports,train_candidate_lines=sum(x['split']=='train_candidate' for x in candidates),train_candidate_queries=sum(len(x['targets']) for x in candidates if x['split']=='train_candidate'),reserved_candidate_lines=sum(x['split']=='reserved_candidate' for x in candidates),reserved_candidate_queries=sum(len(x['targets']) for x in candidates if x['split']=='reserved_candidate'),optimizer_updates=0,models_loaded=False,training_ready=False,music_quality_verified=False,promoted=False,installed=False,limitations='Complete compiler MIDI observation candidates, not source-symbol annotations or proof of aesthetic quality. Score-output indices are compiler outputs, not extra independent works. Same collection never split. Historical cross-repertoire duplicates still require audit before admission. New reserved candidates have not been used to inspect model outputs; old dev remains historically reused.')
 (ROOT/'training/reports/studio-paganini-v224.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report['train_candidate_queries'],report['reserved_candidate_queries'],flush=True)
if __name__=='__main__':main()
