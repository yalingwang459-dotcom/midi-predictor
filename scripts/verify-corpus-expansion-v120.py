#!/usr/bin/env python3
"""Whole-source repeat execution and independent row/clock/MIDI reconstruction."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond
from training.notation_events import source_sections
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi
from training.barline_repeat_execution import execute_two_section_bars
from training.source_repeat_execution import unfold_scores

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 m=module('p112','scripts/prepare-fresh-evaluation-v112.py');datasets={};counts={};witnesses=[];midi_pairs=0;conversions=0;recompiled=0;records_all=[]
 for batch in ['barline-execution-v120','vocal-expansion-v120','vocal-expansion-v120-additional']:
  base=ROOT/'training/source-candidates'/batch;reportfile=ROOT/'training/reports'/(batch+'-sources.json');report=json.loads(reportfile.read_text());assert sha((base/'protocol.json').read_bytes())==report['protocol_sha256'];nf=base/'notation-lines.json';assert sha(nf.read_bytes())==report['notation_sha256'];lines=json.loads(nf.read_text())['lines'];archive=ROOT/'training/research-archives'/batch/'train-candidate-records.jsonl.gz';raw=gzip.decompress(archive.read_bytes());assert sha(raw)==report['source_record_sha256'];expected=[];run=ROOT/'training/runs'/batch;verify=run/'independent-recompile';verify.mkdir(exist_ok=True)
  for spec in report['sources']:
   slug=spec['slug'];folder=base/slug;workrun=run/slug
   if batch=='barline-execution-v120':
    for file in spec['files']:
     original=folder/'original'/Path(file['path']).name;source=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show','2144afd6f52d56c5b6995b8b589ef1268b3139f0:'+file['path']]);assert sha(source)==file['source_sha256'] and original.read_bytes()==source;args=[str(lilypond.executable('convert-ly'))]+(['--to=2.24.3'] if slug=='devienne-op71' else [])+[str(original.resolve())];c=subprocess.run(args,capture_output=True,check=True).stdout;assert sha(c)==file['converted_sha256']==sha((folder/'converted'/original.name).read_bytes());conversions+=1
    text=(folder/'converted'/spec['definition_file']).read_text();proof=[]
    for variable in spec['variables']:text,e=execute_two_section_bars(text,variable);proof.append(e)
    assert proof==spec['execution'] and text==(folder/'executed'/spec['definition_file']).read_text();compiler=str(lilypond.executable()) if slug=='quantz-allegro' else '/workspace/lilypond-stable-2243/lilypond-binaries/bin/lilypond'
    for label in ['original','executed']:
     assert m.equal_midi(workrun/(label+'-baseline.midi'),workrun/(label+'-observed.midi'));midi_pairs+=1
    old,_,_=m.export(workrun/'original.tsv');new,_,_=m.export(workrun/'executed.tsv')
    for witness in spec['whole_voice_section_witnesses']:
     orig=old[witness['original_stream']];actual=new[witness['executed_stream']];sections=source_sections(orig);assert len(sections)==2;expected_music=[];cursor=Fraction(0)
     for segment in [sections[0],sections[0],sections[1],sections[1]]:
      for e in segment['events']:
       if e['kind'] in ['note','rest','skip','multirest','tie']:expected_music.append((e['kind'],str(Fraction(e['onset_quarters'])-Fraction(segment['start_quarters'])+cursor),e['grace_offset_quarters'],e['pitch_midi'],e['duration_quarters']))
      cursor+=Fraction(segment['duration_quarters'])
     actual_music=[(e['kind'],e['onset_quarters'],e['grace_offset_quarters'],e['pitch_midi'],e['duration_quarters']) for e in actual if e['kind'] in ['note','rest','skip','multirest','tie']];assert expected_music==actual_music;witnesses.append(dict(work=spec['work'],original_stream=witness['original_stream'],source_executed_stream=witness['executed_stream'],all_source_events_in_two_exact_passes=True))
    if not spec['eligible']:continue
    line=spec['principal_voice'];events_key='original_executed_events';full=new
   else:
    original=folder/Path(spec['path']).name;rawsource=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show','2144afd6f52d56c5b6995b8b589ef1268b3139f0:'+spec['path']]);assert original.read_bytes()==rawsource and sha(rawsource)==spec['source_sha256'];c=subprocess.run([str(lilypond.executable('convert-ly')),str(original.resolve())],capture_output=True,check=True).stdout;assert sha(c)==spec['converted_sha256']==sha((folder/'converted.ly').read_bytes());conversions+=1;expanded,n=unfold_scores(c.decode());assert expanded==(workrun/'unfolded-baseline.ly').read_text()
    for label in ['original','unfolded']:
     before=sorted(workrun.glob(label+'-baseline*.midi'));after=sorted(workrun.glob(label+'-observed*.midi'));assert before and len(before)==len(after)
     for a,b in zip(before,after):assert m.equal_midi(a,b);midi_pairs+=1
    if not spec['eligible']:continue
    line=spec['line'];events_key='original_unfolded_events';full,_,_=m.export(workrun/'unfolded.tsv');compiler=str(lilypond.executable())
   item=lines[line];streams,_,_=m.export(workrun/'primary.tsv');voice=next(e for e in streams.values() if any(x['kind']=='note' for x in e));assert voice==item[events_key];matches=[i for i,e in full.items() if m.music_signature(e)==m.music_signature(voice)];assert len(matches)==1;resolved,chains=resolve_ties(voice);assert resolved==item['resolved_events'] and chains==item['tie_chains'];assert m.equal_midi(workrun/'primary-baseline.midi',workrun/'primary-observed.midi');midi_pairs+=1;target=verify/(slug+'-primary')
   include=folder/'executed' if batch=='barline-execution-v120' else folder
   with target.with_suffix('.log').open('w') as log:subprocess.run([compiler,'-I',str(include.resolve()),'-dno-print-pages','-o',str(target.resolve()),str((workrun/'primary-baseline.ly').resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
   assert m.equal_midi(target.with_suffix('.midi'),workrun/'primary-baseline.midi');recompiled+=1;rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in read_monophonic_midi(workrun/'primary-baseline.midi')['notes']];_,_,resets=timing_trace(tokens,trace);assert len(resets)==spec['observed_phase_resets']
   for row in rows:row.update(split_group=spec['group'],source_split='train_candidate',domain=spec['domain'],training_admitted=False,source_order='source_barline_two_passes_each_S1S1S2S2' if batch=='barline-execution-v120' else 'compiler_unfolded_explicit_repeats')
   expected.extend(rows)
  decoded=[json.loads(s) for s in raw.splitlines()];assert expected==decoded;datasets[batch]=dict(records=len(decoded),source_record_sha256=sha(raw),eligible_works=[s['work'] for s in report['sources'] if s['eligible']]);records_all.extend(decoded)
 old=[]
 for name in ['spacing-events-v90','division-sources-v96','horn-studies-v105']:old.extend(json.loads(s) for s in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 oldworks={r['canonical_work'] for r in old};fresh=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text());other=json.loads((ROOT/'training/evaluation-reserved/boismortier-op40-v119/protocol.json').read_text());works={r['canonical_work'] for r in records_all};assert works.isdisjoint(oldworks) and works.isdisjoint(s['work'] for s in fresh['sources']) and not any(w.startswith(other['canonical_work_prefix']) for w in works);assert len(works)==3 and len(records_all)==751
 vocab=json.loads((ROOT/'training/reports/horn-expansion-v106-protocol.json').read_text());counts=dict(n=len(records_all),unknown_duration=sum(r['target']['written_duration_quarters'] not in vocab['durations'] for r in records_all),unknown_wait=sum(str(sum((Fraction(t['written_duration_quarters']) for t in r['target_intervening_timing']),Fraction(0))) not in vocab['waits'] for r in records_all));out=dict(all_checks_passed=True,datasets=datasets,source_section_witnesses=witnesses,observer_midi_pairs=midi_pairs,whole_primary_voice_recompiles=recompiled,official_conversions_repeated=conversions,timing_vocabulary_coverage=counts,new_works_disjoint_from_current_train_and_reserved=True,boismortier_collection_untouched=True,models_loaded=False,optimizer_updates=0,installed=False);(ROOT/'training/reports/corpus-expansion-v120-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(records_all),'MIDI pairs',midi_pairs,'recompiles',recompiled,flush=True)
if __name__=='__main__':main()
