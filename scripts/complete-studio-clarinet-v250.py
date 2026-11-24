"""Recover obsolete beaming syntax with exact emitted-MIDI identity checks."""
import json,gzip,re,sys,subprocess,tarfile,importlib.util
from pathlib import Path
from fractions import Fraction as Q
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history
spec=importlib.util.spec_from_file_location('clarinet_v249',ROOT/'scripts/prepare-studio-clarinet-v249.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def midi_messages(path):
 m=mido.MidiFile(path);return m.ticks_per_beat,[[x.dict() for x in t] for t in m.tracks]
def repeat_counts(notes):
 p=[n['pitch'] for n in notes];out={}
 for length in (2,3,4,8):
  exits=continues=0
  for i in range(length-1,len(p)-1):
   if len(set(p[i-length+1:i+1]))==1:
    if p[i+1]==p[i]:continues+=1
    else:exits+=1
  out[str(length)]=dict(exit=exits,continue_=continues)
 return out

def main():
 existing=ROOT/'training/reports/studio-clarinet-v250.json'
 if existing.exists() and json.loads(existing.read_text()).get('complete'):
  done=json.loads(existing.read_text());folder=ROOT/'training/research-archives/studio-clarinet-v250';assert sha(folder/'candidates.json.gz')==done['candidate_sha256'] and sha(folder/'source-and-compiler-evidence.tar.gz')==done['archive_sha256'];print('Already complete;0new sources/optimizer updates');return
 oldpath=ROOT/'training/reports/studio-clarinet-v249.json';old=json.loads(oldpath.read_text());assert old['complete'];oldfolder=ROOT/'training/research-archives/studio-clarinet-v249';assert sha(oldfolder/'candidates.json.gz')==old['candidate_sha256'];lines=json.loads(gzip.decompress((oldfolder/'candidates.json.gz').read_bytes()));folder=ROOT/'training/research-archives/studio-clarinet-v250';folder.mkdir(exist_ok=True);workdir=ROOT/'training/runs/studio-clarinet-v250';workdir.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-clarinet-v250-protocol.json';failed=[x for x in old['sources'] if not x['eligible']];assert len(failed)==2
 p=dict(date='2026-11-24',parent_report_sha256=sha(oldpath),parent_source_archive_sha256=old['archive_sha256'],repair='Remove ONLY one obsolete Scheme override-auto-beam-setting call in each failed converted score. This call sets visual beaming, never edits pitch/rhythm/tempo/ties/repeats. Require exact full MIDI-message and tick-resolution identity with original conversion attempt emitted MIDI, despite original fatal engraving diagnostic. Keep both failures and witnesses in v249 archive. No silent source substitution.',sources=[dict(title=x['title'],converted_sha256=sha(ROOT/'training/runs/studio-clarinet-v249'/Path(x['original_path']).stem/'converted.ly'),original_emitted_MIDI_sha256=sha(ROOT/'training/runs/studio-clarinet-v249'/Path(x['original_path']).stem/'baseline.midi')) for x in failed],split='Entire Thirty Caprices collection remains one quarantined_training_candidate_NOT_admitted group, including all five acquired numbers/editions; no fresh blind claim',models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 results=[]
 for x in failed:
  stem=Path(x['original_path']).stem;directory=workdir/stem;directory.mkdir(exist_ok=True);before=ROOT/'training/runs/studio-clarinet-v249'/stem/'baseline.ly';text=before.read_text();pattern=r"#\(override-auto-beam-setting '\(end 1 8 [24] 4\) 4 8\)";adapted,n=re.subn(pattern,'',text);assert n==1,'Compatibility edit must match exactly one known visual call';outputs=module.compile_file(adapted,directory/'compatible.ly');assert len(outputs)==1;witness=outputs[0];prior=before.with_suffix('.midi');assert midi_messages(prior)==midi_messages(witness),'Visual compatibility edit changed MIDI';r=read_monophonic_midi(witness);assert r['meters'] and all(e['tick']==0 for e in r['meters']);meter=[r['meters'][-1]['numerator'],r['meters'][-1]['denominator']];tpb=r['ticks_per_quarter'];notes=[dict(pitch=n['pitch'],start_beat=n['onset_tick']/tpb,duration_beats=(n['onset_tick']+n['duration_tick'])/tpb-n['onset_tick']/tpb,velocity=n['velocity']) for n in r['notes']];targets=[]
  for i,(a,b) in enumerate(zip(r['notes'],r['notes'][1:])):
   gap=b['onset_tick']-a['onset_tick']-a['duration_tick'];assert gap>=0;targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(Q(b['duration_tick'],tpb)),onset_delta_quarters=str(Q(b['onset_tick']-a['onset_tick'],tpb)),silence_quarters=str(Q(gap,tpb))))
  line=dict(line=stem,work=x['group'],group=x['group'],source_title=x['title'],split=x['split'],domain=x['role'],source_edition_license=x['license_declaration'],source_sha256=x['source_sha256'],source_MIDI_path=str(witness.relative_to(ROOT)),source_MIDI_sha256=sha(witness),meter=meter,notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False);lines.append(line);results.append(dict(title=x['title'],MIDI_identity_verified=True,original_input_sha256=sha(before),compatible_input_sha256=sha(directory/'compatible.ly'),original_MIDI_sha256=sha(prior),compatible_MIDI_sha256=sha(witness),coverage=module.coverage(notes)))
 assert len(lines)==5 and len({x['group'] for x in lines})==1;lines.sort(key=lambda l:l['line']);cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(lines,separators=(',',':')).encode(),mtime=0));archive=folder/'source-and-compiler-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  f.add(oldfolder/'source-and-compiler-evidence.tar.gz',arcname='v249-original-evidence.tar.gz')
  for file in sorted(workdir.rglob('*')):
   if file.is_file():f.add(file,arcname=str(file.relative_to(ROOT)))
 coverage=[dict(line=l['line'],**module.coverage(l['notes']),repeat_contexts=repeat_counts(l['notes'])) for l in lines];keys=('targets','immediate_repeat_targets','repeat_exit','repeat_continue','direction_exit','direction_continue');total={k:sum(x[k] for x in coverage) for k in keys}
 # Finite whole-span interval/rhythm collisions with existing candidate archives.
 def tokens(l):return tuple((t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters'])),str(Q(t['silence_quarters']))) for t in l['targets'])
 collisions=[];checked=0;inputs=[]
 for name in ('studio-midi-v196','studio-repertoire-v205','studio-spans-v236','studio-loeillet-v225','studio-paganini-v224','studio-solo-flute-v239'):
  path=ROOT/'training/research-archives'/name/'candidates.json.gz';others=json.loads(gzip.decompress(path.read_bytes()));inputs.append(dict(archive=name,sha256=sha(path),lines=len(others)))
  for a in lines:
   for b in others:
    checked+=1
    if tokens(a)==tokens(b):collisions.append(dict(new=a['line'],existing=b['line'],split=b['split'],archive=name))
 out=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),archive_sha256=sha(archive),parent_report_sha256=sha(oldpath),compatible_sources=results,coverage=coverage,counts=total,eligible_pieces=5,collection_groups=1,repeat_coverage_requirement_met=bool(total['repeat_exit'] and total['repeat_continue']),collision_inputs=inputs,exact_whole_span_pairs_checked=checked,exact_whole_span_collisions=collisions,limits='Exact full-span equality only, not a short-motif, approximate or exhaustive plagiarism/lineage certificate. Compiled performance event labels, not written attack/tie/grace annotations. Original source roles/PDheaders retained. No training admission, optimizer/model calls, installer or musicality claim.',models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,installed=False,promoted=False);write(ROOT/'training/reports/studio-clarinet-v250.json',out);print('COMPLETE',total,flush=True)
if __name__=='__main__':main()
