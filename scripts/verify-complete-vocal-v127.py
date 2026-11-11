#!/usr/bin/env python3
"""Independent pinned-source conversion, whole-voice/MIDI and candidate checks."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import lilypond,mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_repeat_execution import unfold_scores
from training.source_repeat_markers import code_mask
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def track_notes(track,tpq):
 tick=0;active={};notes=[]
 for msg in track:
  tick+=msg.time
  if msg.type=='note_on' and msg.velocity:
   if msg.note in active:raise ValueError('Overlapping equal MIDI pitches')
   active[msg.note]=tick
  elif msg.type=='note_off' or msg.type=='note_on' and msg.velocity==0:
   if msg.note in active:
    onset=active.pop(msg.note);notes.append((Fraction(onset,tpq),Fraction(tick-onset,tpq),msg.note))
 assert not active
 return sorted(notes)
def main():
 base=ROOT/'training/source-candidates/complete-vocal-v127';run=ROOT/'training/runs/complete-vocal-v127';report=json.loads((ROOT/'training/reports/complete-vocal-v127-sources.json').read_text());assert sha((base/'protocol.json').read_bytes())==report['protocol_sha256'];protocol=json.loads((base/'protocol.json').read_text());nf=base/'notation-lines.json';assert sha(nf.read_bytes())==report['notation_sha256'];lines=json.loads(nf.read_text())['lines'];m=mod('source127verify','scripts/prepare-fresh-evaluation-v112.py');records=[];pairs=0;recompiles=0;profiles=[];quarantines=[];whole_track_matches=[]
 for spec in report['sources']:
  folder=base/spec['slug'];wr=run/spec['slug'];raw=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',protocol['revision']+':'+spec['path']]);assert raw==(folder/Path(spec['path']).name).read_bytes() and sha(raw)==spec['source_sha256'];assert b'Public Domain' in raw;converted=subprocess.run([str(lilypond.executable('convert-ly')),str((folder/Path(spec['path']).name).resolve())],capture_output=True,check=True).stdout;assert converted==(folder/'converted.ly').read_bytes() and sha(converted)==spec['converted_sha256'];text=converted.decode();expanded,_=unfold_scores(text);assert (wr/'original-baseline.ly').read_text()==text and (wr/'unfolded-baseline.ly').read_text()==expanded
  for label in ['original','unfolded','primary']:
   before=sorted(wr.glob(label+'-baseline*.midi'));after=sorted(wr.glob(label+'-observed*.midi'));assert len(before)==len(after)>0
   for a,b in zip(before,after):assert m.equal_midi(a,b);pairs+=1
  mask=code_mask(text);first=re.search(r'\\(?:book|score)\s*\{',mask);prefix=text[:first.start()];wrapper=prefix+'\n\\score { \\unfoldRepeats \\new Staff << \\new Voice = "source-global" { \\global } \\new Voice = "vocal-whole-source" { \\'+spec['variable']+' } >> \\layout {} \\midi {} }\n';assert wrapper==(wr/'primary-baseline.ly').read_text();full,ids,_=m.export(wr/'unfolded.tsv');isolated,_,_=m.export(wr/'primary.tsv');voice=next(e for e in isolated.values() if any(x['kind']=='note' for x in e));matches=[i for i,e in full.items() if m.music_signature(e)==m.music_signature(voice)]
  if not spec['eligible']:
   assert not matches;strip=lambda e:[x for x in m.music_signature(e) if x[0]!='skip'];near=[i for i,e in full.items() if strip(e)==strip(voice)];quarantines.append(dict(work=spec['work'],exact_matches=matches,note_rest_tie_matches_ignoring_skips=near,matching_source_voice_ids=[ids[i] for i in near],excluded_source_skips=[dict(stream=i,event=e) for i in near for e in full[i] if e['kind']=='skip'],admission_relaxed=False));continue
  assert len(matches)==1;line=spec['line'];item=lines[line];assert voice==item['original_unfolded_events'];resolved,ties=resolve_ties(voice);assert resolved==item['resolved_events'] and ties==item['tie_chains'];new,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);_,_,resets=timing_trace(tokens,trace);assert len(resets)==spec['observed_phase_resets'];notes=read_monophonic_midi(wr/'primary-baseline.midi')['notes'];assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in notes];target=run/'independent-recompile'/spec['slug'];target.parent.mkdir(exist_ok=True);m.compile_source(wrapper,target.with_suffix('.ly'),target,folder);assert m.equal_midi(target.with_suffix('.midi'),wr/'primary-baseline.midi');recompiles+=1
  original=mido.MidiFile(wr/'unfolded-baseline.midi');primary=mido.MidiFile(wr/'primary-baseline.midi');reference=[track_notes(t,primary.ticks_per_beat) for t in primary.tracks];reference=[n for n in reference if n];assert len(reference)==1;matching_tracks=[]
  for i,track in enumerate(original.tracks):
   try:actual=track_notes(track,original.ticks_per_beat)
   except ValueError:continue
   if actual==reference[0]:matching_tracks.append(i)
  assert len(matching_tracks)==1;whole_track_matches.append(dict(work=spec['work'],whole_score_midi_track=matching_tracks[0],exact_onset_duration_pitch_match=True,attacks=len(reference[0])))
  profile={str(n):Counter() for n in [2,3,4,8,16]};long_witnesses=[]
  for index,row in enumerate(new):
   row.update(split_group=spec['group'],source_split='train_candidate',domain=spec['domain'],training_admitted=False,source_order='compiler_unfolded_explicit_repeats');records.append(row);pitches=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];same=0
   for pitch in reversed(pitches):
    if pitch!=pitches[-1]:break
    same+=1
   label='repeat' if row['target']['pitch']==pitches[-1] else 'exit'
   for n in [2,3,4,8,16]:
    if same>=n:profile[str(n)][label]+=1
   uninterrupted=0
   for t in reversed(row['observed']):
    if t['pitch']!=pitches[-1]:break
    uninterrupted+=1
   if same>=8:long_witnesses.append(dict(candidate_record_index=index,source_previous_event_index=row['source_previous_event_index'],observed_equal_attacks=same,uninterrupted_equal_attacks=uninterrupted,previous_pitch=pitches[-1],next_pitch=row['target']['pitch'],next_label=label))
  profiles.append(dict(work=spec['work'],profile={k:dict(v) for k,v in profile.items()},at_least8_witnesses=long_witnesses))
 raw=gzip.decompress((ROOT/'training/research-archives/complete-vocal-v127/train-candidate-records.jsonl.gz').read_bytes());assert sha(raw)==report['source_record_sha256'];assert [json.loads(s) for s in raw.splitlines()]==records and len(records)==168;train=mod('old127verify','scripts/train-complete-expansion-v121.py').setup();oldrows,old,horn,val,new=train[:5];reserved=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text());used={oldrows[i]['canonical_work'] for i in old+horn+val+new}|{x['work'] for x in reserved['sources']};assert {r['canonical_work'] for r in records}.isdisjoint(used);assert all(not r['canonical_work'].startswith('BoismortierJBd:Op40:') for r in records);prior=json.loads((ROOT/'training/reports/repeat-replay-v125-protocol.json').read_text());unknown_d=sum(r['target']['written_duration_quarters'] not in prior['durations'] for r in records);unknown_w=sum(str(sum((Fraction(t['written_duration_quarters']) for t in r['target_intervening_timing']),Fraction(0))) not in prior['waits'] for r in records)
 out=dict(all_checks_passed=True,source_report_sha256=sha((ROOT/'training/reports/complete-vocal-v127-sources.json').read_bytes()),records=len(records),official_conversions_repeated=2,observer_midi_pairs=pairs,whole_primary_recompiles=recompiles,whole_score_voice_track_witnesses=whole_track_matches,profiles=profiles,quarantines=quarantines,unknown_duration_vs_v125=unknown_d,unknown_wait_vs_v125=unknown_w,disjoint_from_current_train_and_reserved_works=True,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/complete-vocal-v127-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(records),'MIDI pairs',pairs,flush=True)
if __name__=='__main__':main()
