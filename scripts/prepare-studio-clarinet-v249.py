"""Source-only solo clarinet collection coverage preflight. No model calls."""
import json,gzip,hashlib,re,subprocess,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.score_reference import read_monophonic_midi
from training.source_repeat_markers import code_mask
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history
from training.source_pattern_transitions import transition_kind
REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';REPO=Path('/tmp/mutopia-v249');BIN=Path('/workspace/lilypond-stable-2243/lilypond-binaries/bin')

def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def compile_file(text,path):
 path.write_text(text);log=path.with_suffix('.log')
 with log.open('w') as f:r=subprocess.run([str(BIN/'lilypond'),'-dno-print-pages','-o',str(path.with_suffix('').resolve()),str(path.resolve())],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise ValueError('Compiler failed; full log retained')
 return sorted(path.parent.glob(path.stem+'*.midi'))
def coverage(notes):
 p=[x['pitch'] for x in notes];runs=[];i=0
 while i<len(p):
  j=i+1
  while j<len(p) and p[j]==p[i]:j+=1
  runs.append(j-i);i=j
 counts={kind:sum(transition_kind(p,i)==kind for i in range(len(p)-1)) for kind in ('direction_exit','direction_continue','repeat_exit','repeat_continue')}
 counts.update(attacks=len(p),targets=len(p)-1,immediate_repeat_targets=sum(a==b for a,b in zip(p,p[1:])),maximum_identical_pitch_run=max(runs),same_pitch_run_histogram={str(n):runs.count(n) for n in sorted(set(runs))})
 return counts

def main():
 folder=ROOT/'training/research-archives/studio-clarinet-v249';folder.mkdir(exist_ok=True);src=ROOT/'training/source-candidates/studio-clarinet-v249';src.mkdir(exist_ok=True);run=ROOT/'training/runs/studio-clarinet-v249';run.mkdir(exist_ok=True);rp=ROOT/'training/reports/studio-clarinet-v249.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0new sources/optimizer updates');return
 assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REV
 tree=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',REV,'ftp/CavalliniE'],text=True).splitlines();paths=[p for p in tree if p.endswith('.ly')];expected=[f'ftp/CavalliniE/CavalliniNo{n}/CavalliniNo{n}.ly' for n in (1,3,4,7,8)];assert paths==expected
 group='CavalliniE:ThirtyCaprices:complete-collection-all-editions';protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups']);assert group not in protected;specs=[]
 for path in paths:
  raw=subprocess.check_output(['git','-C',str(REPO),'show',REV+':'+path]);name=Path(path).name;dest=src/name;dest.write_bytes(raw);text=raw.decode('utf-8-sig');assert 'mutopiainstrument = "Clarinet"' in text and 'copyright = "Public Domain"' in text and 'placed in the public domain by the typesetter' in text;specs.append(dict(repository_path=path,original_path=str(dest.relative_to(ROOT)),source_sha256=sha(dest),title=re.search(r'mutopiatitle\s*=\s*"([^"]+)"',text).group(1),license_declaration='Public Domain, as declared by typesetter in source header',maintainer='Garrett Fitzgerald',historical_edition='Carl Fisher,1909',group=group,role='single_staff_solo_clarinet_caprice_technical_repertoire_NOT_aesthetic_gold',split='quarantined_training_candidate_NOT_admitted'))
 pp=ROOT/'training/reports/studio-clarinet-v249-protocol.json';protocol=dict(date='2026-11-24',repository='https://github.com/MutopiaProject/MutopiaProject',revision=REV,sources=specs,compiler_version=subprocess.check_output([str(BIN/'lilypond'),'--version'],text=True).splitlines()[0],design='Freeze complete five-file Cavallini roster before compiling or counting patterns. One complete Thirty Caprices collection group, no train/holdout split by number or variant. Preserve original sources, conversion logs, transformed compilation inputs and exact MIDI. Unfold source repeat notation at score root only. Reject grace notation, unsupported includes, polyphony, invalid notes or meter changes; never highest-note extraction, cutting, stripping grace, repairing overlaps or invented repeat targets. Candidate events are compiled performance MIDI attacks and performed duration/gaps (including articulation/tied sustain), NOTsource-symbol/notated-duration annotation. No source event identity certification or training admission in this pass.',acceptance='At least one verified source example of each four-identical-note exit AND continuation needed before any future claim of filling that specific coverage gap. Other patterns and directions counted separately. If absent, report absent, do not manufacture notes or reclassify shorter repeats. No training or promotion based on target count alone.',rights='Source public-domain declarations archived with original attribution; no assertion about general model licensing. Existing BY-SA training data remains separate. No NC material introduced.',lineage='No earlier textual Cavallini identity hits found in project reports/scripts; whole-work and interval/rhythm collision review still needed. Not certified fresh blind material.',models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[];candidates=[];parity=0
 for spec in specs:
  name=Path(spec['original_path']).name;directory=run/Path(name).stem;directory.mkdir(exist_ok=True);source=ROOT/spec['original_path'];text=source.read_text();item=dict(**spec,eligible=False)
  try:
   mask=code_mask(text);assert not re.search(r'\\(?:grace|acciaccatura|appoggiatura|afterGrace|include)\b',mask),'Grace/include notation not supported in whole-MIDI observation pass'
   assert len(re.findall(r'\\new\s+Staff\b',mask))==1,'Not exactly one explicit source staff'
   version=re.search(r'\\version\s+"([^"]+)"',text).group(1);converted=subprocess.run([str(BIN/'convert-ly'),'--from='+version,str(source.resolve())],capture_output=True);(directory/'conversion.log').write_bytes(converted.stderr);assert converted.returncode==0,'Version conversion failed';(directory/'converted.ly').write_bytes(converted.stdout);music=converted.stdout.decode();roots=list(re.finditer(r'\\score\s*\{',code_mask(music)));assert len(roots)==1,'Unexpected score count'
   root=roots[0];music=music[:root.end()]+' \\unfoldRepeats '+music[root.end():];outputs=compile_file(music,directory/'baseline.ly');assert len(outputs)==1,'Unexpected performance outputs';witness=outputs[0];r=read_monophonic_midi(witness);assert r['meters'] and all(e['tick']==0 for e in r['meters']),'Missing meter or meter change: entire piece excluded';meter=[r['meters'][-1]['numerator'],r['meters'][-1]['denominator']];tpb=r['ticks_per_quarter'];notes=[dict(pitch=n['pitch'],start_beat=n['onset_tick']/tpb,duration_beats=(n['onset_tick']+n['duration_tick'])/tpb-n['onset_tick']/tpb,velocity=n['velocity']) for n in r['notes']];history=midi_note_history(notes,meter);targets=[]
   for i,(a,b) in enumerate(zip(r['notes'],r['notes'][1:])):
    gap=b['onset_tick']-a['onset_tick']-a['duration_tick'];assert gap>=0
    targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(Q(b['duration_tick'],tpb)),onset_delta_quarters=str(Q(b['onset_tick']-a['onset_tick'],tpb)),silence_quarters=str(Q(gap,tpb))))
   for i in (0,3,len(targets)-1):
    for length in (1,4,16,32):
     window,_=runtime_window_notes(notes,i,length,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,meter);parity+=1
   counts=coverage(notes);line=dict(line=Path(name).stem,work=group,group=group,source_title=spec['title'],split=spec['split'],domain=spec['role'],source_edition_license=spec['license_declaration'],source_sha256=spec['source_sha256'],source_MIDI_path=str(witness.relative_to(ROOT)),source_MIDI_sha256=sha(witness),meter=meter,notes=notes,history=history,targets=targets,training_ready=False);candidates.append(line);item.update(eligible=True,**counts,source_MIDI_path=line['source_MIDI_path'],source_MIDI_sha256=line['source_MIDI_sha256'],converted_sha256=sha(directory/'converted.ly'),compile_input_sha256=sha(directory/'baseline.ly'),meter=meter)
  except (AssertionError,ValueError) as e:item['exclusion_reason']=str(e) or type(e).__name__
  results.append(item);print(spec['title'],'eligible',item['eligible'],item.get('exclusion_reason',item.get('targets')),flush=True)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(candidates,separators=(',',':')).encode(),mtime=0));archive=folder/'source-and-compiler-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for base in (src,run):
   for file in sorted(base.rglob('*')):
    if file.is_file():f.add(file,arcname=str(file.relative_to(ROOT)))
 total={k:sum(x.get(k,0) for x in results) for k in ('targets','immediate_repeat_targets','repeat_exit','repeat_continue','direction_exit','direction_continue')};out=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),archive_sha256=sha(archive),sources=results,collection_groups=1,eligible_pieces=len(candidates),runtime_parity_checks=parity,counts=total,four_same_note_coverage_gap_filled=bool(total['repeat_exit'] and total['repeat_continue']),models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,installed=False,promoted=False);write(rp,out);print('COMPLETE',total,flush=True)
if __name__=='__main__':main()
