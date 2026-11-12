#!/usr/bin/env python3
"""Full original solo-violin form candidate, no extraction or TRAIN admission."""
import hashlib,importlib.util,json,re,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.explicit_include_adapter import resolve_violin_includes
REPO='/tmp/solo-score-mutopia';REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0';DIRECTORY='ftp/BachJS/BWV1002/partita-1/partita-1-lys'
def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def midi_paths(prefix):return [prefix.with_suffix('.midi')]+[prefix.with_name(prefix.name+'-'+str(i)).with_suffix('.midi') for i in range(1,8)]
def main():
 base=ROOT/'training/source-candidates/form-candidate-v148';original=base/'original';original.mkdir(parents=True,exist_ok=True);archive=ROOT/'training/research-archives/form-candidate-v148';archive.mkdir(exist_ok=False)
 helper=mod('compile148','scripts/prepare-fresh-evaluation-v112.py');required=['header.ly','violin.ly','solo-violin-partita-i.ly']+[str(i)+suffix for i in range(1,9) for suffix in ['.ly','-violin.ly']];sources=[]
 for name in required:
  raw=subprocess.check_output(['git','-C',REPO,'show',REV+':'+DIRECTORY+'/'+name])
  if (original/name).exists():assert (original/name).read_bytes()==raw
  else:(original/name).write_bytes(raw)
  sources.append(dict(path=DIRECTORY+'/'+name,local_path=str((original/name).relative_to(ROOT)),sha256=sha(raw)))
 header=(original/'header.ly').read_text();assert 'license = "Public Domain"' in header and 'Partita I for Solo Violin' in header
 titles=[]
 for i in range(1,9):
  text=(original/f'{i}-violin.ly').read_text();title=re.findall(r'piece\s*=\s*"([^"]*)"',text);assert len(title)==1;titles.append(title[0])
 assert all(titles[i]=='Double' for i in [1,3,5,7])
 rows,old,horn,val,new,*rest=mod('membership148','scripts/train-prefix-memory-v131.py').setup();vocals=rest[-1];train=old+horn+new+vocals;assert not any(rows[i]['canonical_work']=='BachJS:BWV1002' for i in train+val)
 adapted=base/'adapted';adapted.mkdir(exist_ok=False)
 for name in required:shutil.copy2(original/name,adapted/name)
 aggregate=(original/'solo-violin-partita-i.ly').read_text();fixed,changes=resolve_violin_includes(aggregate);(adapted/'solo-violin-partita-i.ly').write_text(fixed)
 assert all((adapted/name).read_bytes()==(original/name).read_bytes() for name in required if name!='solo-violin-partita-i.ly')
 protocol=dict(include_adapter_changes=changes,original_entry_compiles=False,original_failure_archive='training/research-archives/form-candidate-v148-stopped-includes',experiment='v148 whole BWV1002solo violin formal-relation candidate',repository='https://github.com/MutopiaProject/MutopiaProject',revision=REV,canonical_work='BachJS:BWV1002',group='BachJS:BWV1002:all-movements-editions-transpositions',source_entry=DIRECTORY+'/violin.ly',source_files=sources,edition_rights='Original header explicitly declares Public Domain and typesetter dedication; preserve attribution. Not blanket downstream commercial clearance.',attribution='J. S. Bach; edition entered/maintained by Erik Sandberg; source Reproduction of Autograph; Mutopia-2013/01/12-180.',movement_titles=titles,ordered_double_pair_candidates=[[i,i+1] for i in [1,3,5,7]],source_scope='One canonical work, eight movements, four ordered dance/Double pair candidates; violin only. Viola/cello transpositions are same work and not new examples. Printed Double titles and source order are form evidence, not note/beat correspondence, phrase boundaries, cadence classes or aesthetic labels. Do not extract a top note from chords.',verification='Original aggregator failed on + string syntax. Preserve every original; resolve only8include filenames to reviewed violin edition in separate adapted copy. Compare adapted entry, independent direct ordered include list, and observation-only entry; all8MIDIoutputs exact. Inspect whole movement monophony without dropping chord components. No claim original unadapted aggregator compiles, performed repeats unfold, or phrase labels are admitted.',current_train_membership=False,training_admitted=False,models_queried=0,optimizer_updates=0,installed=False)
 pp=base/'protocol.json';pp.write_text(json.dumps(protocol,indent=2)+'\n');entry=(original/'violin.ly').read_text();declared='\\version "2.24.3"\n'+entry
 helper.compile_source(entry,archive/'adapted-entry.ly',archive/'adapted-entry',adapted)
 static='\\version \"2.24.3\"\ninstr=\"violin\"\ninstrument=\"Violin\"\n\\include \"header.ly\"\n'+''.join('\\include \"'+str(i)+'-violin.ly\"\n' for i in range(1,9))
 helper.compile_source(static,archive/'static-entry.ly',archive/'static-entry',original)
 helper.compile_source(declared,archive/'observed-entry.ly',archive/'observed-entry',adapted,archive/'events.tsv')
 first=midi_paths(archive/'adapted-entry');second=midi_paths(archive/'static-entry');third=midi_paths(archive/'observed-entry');assert all(p.exists() for p in first+second+third);assert len(list(archive.glob('adapted-entry*.midi')))==8
 assert all(helper.equal_midi(a,b) and helper.equal_midi(a,c) for a,b,c in zip(first,second,third));streams,ids,anchors=helper.export(archive/'events.tsv');summary=[]
 from training.score_reference import read_monophonic_midi
 import mido
 for index,path in enumerate(first,1):
  mid=mido.MidiFile(path);clock=0;ons=[]
  for msg in mido.merge_tracks(mid.tracks):
   clock+=msg.time
   if msg.type=='note_on' and msg.velocity:ons.append((clock,msg.note))
  result=dict(movement=index,title=titles[index-1],midi_note_attacks=len(ons),simultaneous_note_attack_groups=sum(n>1 for n in __import__('collections').Counter(t for t,_ in ons).values()),midi_sha256=sha(path.read_bytes()),midi_path=str(path.relative_to(ROOT)),monophonic_eligible=False)
  try:melody=read_monophonic_midi(path);result.update(monophonic_eligible=True,strict_monophonic_notes=len(melody['notes']))
  except ValueError as e:result['whole_movement_monophony_rejection']=str(e)
  summary.append(result)
  print('MOVEMENT',index,titles[index-1],result,flush=True)
 out=dict(original_entry_compiles=False,include_adapter_changes=changes,unchanged_other_source_files=18,status='SOURCE_FORM_CANDIDATE_ONLY_NOT_TRAINING_READY',protocol_sha256=sha(pp.read_bytes()),source_files=sources,movements=summary,observer_streams={str(k):dict(voice_id=ids[k],events=len(v),note_events=sum(e['kind']=='note' for e in v)) for k,v in streams.items()},zero_duration_layout_anchors=len(anchors),all8adapted_static_observer_midi_exact=True,matching_midi_pairs=16,printed_form_order_only=True,compiler_native_repeat_semantics_uncertified=True,performed_repeat_order_verified=False,phrase_or_cadence_labels_created=0,note_correspondence_labels_created=0,current_train_membership=False,training_admitted=False,models_queried=0,optimizer_updates=0,installed=False,limits='Compile/observer equality does not certify music quality, whole-source repeat performance order, annotation completeness or phrase alignment. Chordal movements remain intact; monophonic movements alone do not validate all four formal relations for current one-note task. One Bachwork is not cross-style expansion or an installed candidate.')
 (ROOT/'training/reports/form-candidate-v148.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
