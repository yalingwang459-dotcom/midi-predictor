#!/usr/bin/env python3
"""Frozen heldout source acquisition and exact named-line witnesses; no model load."""
import copy,gzip,hashlib,json,re,subprocess,sys
from pathlib import Path,PurePosixPath
from fractions import Fraction
import lilypond,mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.notation_events import engraver_source,parse_export
from training.grace_notation import next_attack_rows,encode_written_events
from training.tied_notation import resolve_ties
from training.observed_meter import timing_trace
from training.source_repeat_markers import code_mask
from training.score_reference import read_monophonic_midi
BASE=ROOT/'training/evaluation-reserved/fresh-melodies-v112';REV=json.loads((BASE/'protocol.json').read_text())['revision'];REPO='/tmp/solo-score-mutopia'
def sha(b):return hashlib.sha256(b).hexdigest()
def observer(path):
 return engraver_source(path,include_silence=True).replace('~a\\n"','~a\\t~a\\n"').replace('(car tf) (cdr tf) extra)',"(car tf) (cdr tf) extra (ly:context-id ctx))")
def add_observer(text,path):
 match=re.search(r'\\version\s+"[^"]+"',text);assert match;return text[:match.end()]+'\n'+observer(path)+text[match.end():]
def export(path):
 standard=[];ids={};anchors=[]
 for line in path.read_text().splitlines():
  f=line.split('\t');assert len(f)==13;stream=int(f[0]);assert stream not in ids or ids[stream]==f[-1];ids[stream]=f[-1]
  if f[1]=='skip' and Fraction(f[8])==0:anchors.append(dict(stream=stream,onset=f[2],grace_offset=f[3]));continue
  standard.append('\t'.join(f[:12]))
 return parse_export('\n'.join(standard)),ids,anchors
def equal_midi(a,b):
 a,b=mido.MidiFile(a),mido.MidiFile(b);return a.ticks_per_beat==b.ticks_per_beat and [[x.dict() for x in t] for t in a.tracks]==[[x.dict() for x in t] for t in b.tracks]
def compile_source(text,path,out,include,events=None):
 written=add_observer(text,events.resolve()) if events else text
 if path.exists():assert path.read_text()==written
 else:path.write_text(written)
 log=path.with_suffix('.log')
 if not (log.exists() and 'compilation successfully completed' in log.read_text()):
  with log.open('w') as f:result=subprocess.run([str(lilypond.executable()),'-I',str(include.resolve()),'-dno-print-pages','-o',str(out.resolve()),str(path.resolve())],stdout=f,stderr=subprocess.STDOUT)
  if result.returncode:raise ValueError('Compile failed: '+str(log))
def music_signature(events):
 return [(e['kind'],e['onset_quarters'],e['grace_offset_quarters'],e['duration_quarters'],e['pitch_midi'],e['meter'],e['bar_position_quarters']) for e in events if e['kind'] in ['note','rest','skip','multirest','tie']]
def main():
 p=json.loads((BASE/'protocol.json').read_text());source_root=ROOT/'training/source-candidates/fresh-heldout-v112';source_root.mkdir(exist_ok=True);run=ROOT/'training/runs/fresh-heldout-v112';run.mkdir(exist_ok=True);reports=[];allrows=[];line_data={};roster=[]
 for spec in p['sources']:
  slug=spec['slug'];folder=source_root/slug;original=folder/'original';converted=folder/'converted';original.mkdir(parents=True,exist_ok=True);converted.mkdir(exist_ok=True);workrun=run/slug;workrun.mkdir(exist_ok=True);report=dict(**spec,files=[],lines=[],edition_license=None,error=None)
  try:
   pending=[PurePosixPath(spec['path']).name];seen=set();entry=pending[0];directory=str(PurePosixPath(spec['path']).parent);version=None
   while pending:
    name=pending.pop(0)
    if name in seen:continue
    seen.add(name)
    if name in ['italiano.ly','deutsch.ly','english.ly','nederlands.ly']:continue
    assert PurePosixPath(name).name==name;repo_path=directory+'/'+name;raw=subprocess.check_output(['git','-C',REPO,'show',REV+':'+repo_path]);rawtext=raw.decode('utf-8-sig');v=re.search(r'\\version\s+"([^"]+)"',rawtext)
    if version is None:assert v;version=v.group(1)
    file=original/name
    if file.exists():assert file.read_bytes()==raw
    else:file.write_bytes(raw)
    output=converted/name
    if not output.exists():
     result=subprocess.run([str(lilypond.executable('convert-ly')),'--from='+(v.group(1) if v else version),str(file.resolve())],capture_output=True);(workrun/(name+'.convert.log')).write_bytes(result.stderr)
     if result.returncode:raise ValueError('Official conversion failed: '+name)
     output.write_bytes(result.stdout)
    report['files'].append(dict(path=repo_path,name=name,source_sha256=sha(raw),converted_sha256=sha(output.read_bytes())));pending.extend(re.findall(r'\\include\s+"([^"]+)"',rawtext))
   text=(converted/entry).read_text();rawtext=(original/entry).read_text(encoding='utf-8-sig');license=re.search(r'copyright\s*=\s*"([^"]+)"',rawtext).group(1);assert license=='Public Domain';report['edition_license']=license;mask=code_mask(text);first=re.search(r'\\(?:book|score)\s*\{',mask);assert first;prefix=text[:first.start()]
   compile_source(text,workrun/'original-baseline.ly',workrun/'original-baseline',converted)
   compile_source(text,workrun/'original-observed.ly',workrun/'original-observed',converted,workrun/'original.tsv')
   before=sorted(workrun.glob('original-baseline*.midi'));after=sorted(workrun.glob('original-observed*.midi'));assert before and len(before)==len(after);assert all(equal_midi(a,b) for a,b in zip(before,after));report['original_midi_observer_pairs']=len(before);original_streams,voice_ids,anchors=export(workrun/'original.tsv');report['original_zero_duration_layout_anchors']=anchors
   for variable in spec['variables']:
    line=slug+':'+variable;lr=dict(line=line,variable=variable,eligible=False,reason=None)
    try:
     wrapper=prefix+'\n\\score { \\new Staff \\new Voice = "fresh-eval" { \\'+variable+' } \\layout { } \\midi { } }\n'
     compile_source(wrapper,workrun/(variable+'-baseline.ly'),workrun/(variable+'-baseline'),converted)
     compile_source(wrapper,workrun/(variable+'-observed.ly'),workrun/(variable+'-observed'),converted,workrun/(variable+'.tsv'))
     bm=workrun/(variable+'-baseline.midi');om=workrun/(variable+'-observed.midi');assert equal_midi(bm,om);streams,ids,zero=export(workrun/(variable+'.tsv'));melodies=[(sid,e) for sid,e in streams.items() if any(x['kind']=='note' for x in e)];assert len(melodies)==1;sid,events=melodies[0];matches=[idx for idx,e in original_streams.items() if (spec['voice_id'] is None or voice_ids[idx]==spec['voice_id']) and music_signature(e)==music_signature(events)];dynamics_skips=[]
     if not matches and spec['voice_id'] is not None:
      # Named whole melody variable excludes parallel dynamic-timeline skips.
      # All notes/rests/ties and their exact onset/duration/meter/phase must match.
      target=[x for x in music_signature(events) if x[0]!='skip'];candidates=[]
      for idx,original_events in original_streams.items():
       if voice_ids[idx]!=spec['voice_id'] or [x for x in music_signature(original_events) if x[0]!='skip']!=target:continue
       if any(x['kind']=='skip' for x in events):continue
       extras=[x for x in original_events if x['kind']=='skip']
       if extras and all(any(n['kind']=='note' and Fraction(n['onset_quarters'])<Fraction(x['onset_quarters'])+Fraction(x['duration_quarters']) and Fraction(n['onset_quarters'])+Fraction(n['duration_quarters'])>Fraction(x['onset_quarters']) for n in original_events) for x in extras):candidates.append(idx)
      if len(candidates)==1:matches=candidates;dynamics_skips=[x for x in original_streams[matches[0]] if x['kind']=='skip']
     assert len(matches)==1,'Named isolated line not uniquely identical to original score voice'
     resolved,chains=resolve_ties(events);rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);midi=read_monophonic_midi(bm);assert [t['pitch'] for t in tokens if t['role'] in ['note','grace']]==[n['pitch'] for n in midi['notes']],'Resolved source attacks do not match MIDI';tv,states,resets=timing_trace(tokens,trace)
     for row in rows:row.update(split_group=spec['group'],evaluation_only=True,domain=spec['domain'])
     offset=len(allrows);allrows.extend(rows);line_data[line]=dict(work=spec['work'],split_group=spec['group'],domain=spec['domain'],original_events=events,resolved_events=resolved,tie_chains=chains,original_score_stream=matches[0],original_voice_id=voice_ids[matches[0]],midi_sha256=sha(bm.read_bytes()),zero_duration_layout_anchors=zero,parallel_original_dynamic_skips=dynamics_skips,training_admitted=False,evaluation_only=True)
     eligible=[i for i,r in enumerate(rows) if sum(t['pitch'] is not None for t in r['observed'])>=8 and len(rows)-i>=32]
     chosen=sorted({eligible[(len(eligible)-1)*num//4] for num in [1,2,3]}) if eligible else []
     for i in chosen:roster.append(dict(record_index=offset+i,work=spec['work'],line=line,split_group=spec['group'],domain=spec['domain'],source_target_event_index=rows[i]['source_target_event_index'],source_future_available=len(rows)-i))
     lr.update(eligible=True,records=len(rows),ties_resolved=len(chains),removed_continuation_attacks=sum(len(x['source_event_indices'])-1 for x in chains),midi_notes=len(midi['notes']),original_score_stream=matches[0],parallel_original_dynamic_skips=len(dynamics_skips),observed_phase_resets=len(resets),frozen_prefixes=len(chosen))
    except (ValueError,AssertionError) as error:lr['reason']=str(error) or type(error).__name__
    report['lines'].append(lr);print(slug,variable,lr,flush=True)
  except (ValueError,AssertionError,subprocess.CalledProcessError) as error:report['error']=str(error) or type(error).__name__;print('SOURCE_REJECT',slug,report['error'],flush=True)
  (folder/'candidate.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
 archive=ROOT/'training/research-archives/fresh-heldout-v112';archive.mkdir(exist_ok=True);raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in allrows).encode();file=archive/'evaluation-records.jsonl.gz'
 if file.exists():assert gzip.decompress(file.read_bytes())==raw
 else:file.write_bytes(gzip.compress(raw,mtime=0))
 (BASE/'notation-lines.json').write_text(json.dumps(dict(evaluation_only=True,training_admitted=False,lines=line_data),separators=(',',':'))+'\n');(BASE/'roster.json').write_text(json.dumps(dict(protocol_sha256=sha((BASE/'protocol.json').read_bytes()),source_records_sha256=sha(raw),models_not_loaded=True,roster=roster),indent=2)+'\n')
 report=dict(status='FROZEN_NEW_SOURCE_EVALUATION_ONLY_NO_MODEL_OUTPUTS',sources=reports,records=len(allrows),eligible_lines=len(line_data),eligible_works=sorted({r['canonical_work'] for r in allrows}),heldout_groups=sorted({r['split_group'] for r in allrows}),prefixes=len(roster),source_records_sha256=sha(raw),notation_sha256=sha((BASE/'notation-lines.json').read_bytes()),roster_sha256=sha((BASE/'roster.json').read_bytes()),optimizer_updates=0,training_admitted=False,installed=False);(ROOT/'training/reports/fresh-heldout-v112-sources.json').write_text(json.dumps(report,indent=2)+'\n');print('FROZEN',len(allrows),len(roster),flush=True)
if __name__=='__main__':main()
