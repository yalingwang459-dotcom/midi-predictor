#!/usr/bin/env python3
"""Whole named source lines with compiler-executed repeat order; no neural models."""
import copy,gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond
from training.source_repeat_markers import code_mask
from training.source_repeat_execution import unfold_scores
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi
BASE=ROOT/'training/source-candidates/complete-lines-v119'
def sha(b):return hashlib.sha256(b).hexdigest()
def helper():
 s=importlib.util.spec_from_file_location('p112',ROOT/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def main():
 p=json.loads((BASE/'protocol.json').read_text());m=helper();run=ROOT/'training/runs/complete-lines-v119';run.mkdir(parents=True,exist_ok=True);reports=[];train=[];reserved=[];line_data={};roster=[]
 for spec in p['sources']:
  folder=BASE/spec['slug'];folder.mkdir(exist_ok=True);workrun=run/spec['slug'];workrun.mkdir(exist_ok=True);raw=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',p['revision']+':'+spec['path']]);source=folder/Path(spec['path']).name
  if source.exists():assert source.read_bytes()==raw
  else:source.write_bytes(raw)
  text=raw.decode('utf-8-sig');conversion=subprocess.run([str(lilypond.executable('convert-ly')),str(source.resolve())],capture_output=True,check=True);converted=folder/'converted.ly';converted.write_bytes(conversion.stdout);(workrun/'conversion.log').write_bytes(conversion.stderr);text=conversion.stdout.decode();report=dict(**{k:v for k,v in spec.items() if k!='lines'},line_specifications=spec['lines'],source_sha256=sha(raw),converted_sha256=sha(conversion.stdout),lines=[],error=None);assert '\\include' not in code_mask(text) or all(x in ['deutsch.ly','english.ly','italiano.ly'] for x in re.findall(r'\\include\s*"([^"]+)"',text));declarations=re.findall(r'(?:copyright|license)\s*=\s*"([^"]+)"',raw.decode('utf-8-sig'));report['edition_license']=next((x for x in declarations if 'Creative Commons' in x or x=='Public Domain'),None)
  if report['edition_license'] is None and b'Public Domain' in raw and b'publicdomain' in raw:report['edition_license']='Public Domain declaration in original typesetter markup'
  assert report['edition_license'] is not None
  try:
   m.compile_source(text,workrun/'original-baseline.ly',workrun/'original-baseline',folder)
   m.compile_source(text,workrun/'original-observed.ly',workrun/'original-observed',folder,workrun/'original.tsv')
   before=sorted(workrun.glob('original-baseline*.midi'));after=sorted(workrun.glob('original-observed*.midi'));assert before and len(before)==len(after) and all(m.equal_midi(a,b) for a,b in zip(before,after));report['original_midi_pairs']=len(before)
   expanded,count=unfold_scores(text);report['score_blocks']=count
   m.compile_source(expanded,workrun/'unfolded-baseline.ly',workrun/'unfolded-baseline',folder)
   m.compile_source(expanded,workrun/'unfolded-observed.ly',workrun/'unfolded-observed',folder,workrun/'unfolded.tsv')
   before=sorted(workrun.glob('unfolded-baseline*.midi'));after=sorted(workrun.glob('unfolded-observed*.midi'));assert before and len(before)==len(after) and all(m.equal_midi(a,b) for a,b in zip(before,after));report['unfolded_midi_pairs']=len(before);streams,ids,anchors=m.export(workrun/'unfolded.tsv');report['zero_duration_layout_anchors']=anchors
   if spec['split']=='quarantine':report['admission']='QUARANTINE_RETURN_ORDER_UNRESOLVED';reports.append(report);print('QUARANTINE',spec['slug'],spec['reason'],flush=True);continue
   mask=code_mask(text);first=re.search(r'\\(?:book|score)\s*\{',mask);assert first;prefix=text[:first.start()]
   for variable,prelude,postlude in spec['lines']:
    line=spec['slug']+':'+variable;item=dict(line=line,variable=variable,eligible=False,reason=None)
    try:
     wrapper=prefix+'\n\\score { \\unfoldRepeats \\new Staff \\new Voice = "whole-source-witness" { '+prelude+' \\'+variable+' '+postlude+' } \\layout {} \\midi {} }\n'
     m.compile_source(wrapper,workrun/(variable+'-baseline.ly'),workrun/(variable+'-baseline'),folder)
     m.compile_source(wrapper,workrun/(variable+'-observed.ly'),workrun/(variable+'-observed'),folder,workrun/(variable+'.tsv'))
     bm=workrun/(variable+'-baseline.midi');assert m.equal_midi(bm,workrun/(variable+'-observed.midi'));isolated,_,zero=m.export(workrun/(variable+'.tsv'));melodies=[e for e in isolated.values() if any(x['kind']=='note' for x in e)];assert len(melodies)==1;events=melodies[0];matches=[i for i,e in streams.items() if m.music_signature(e)==m.music_signature(events)];assert len(matches)==1,'Whole named source does not uniquely match original unfolded voice';resolved,chains=resolve_ties(events);rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);midi=read_monophonic_midi(bm);assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in midi['notes']];tv,sv,resets=timing_trace(tokens,trace)
     for row in rows:row.update(split_group=spec['group'],source_split=spec['split'],domain=spec['domain'],training_admitted=False,evaluation_only=spec['split']=='evaluation_reserved',source_order='compiler_unfolded_explicit_repeats')
     pool=train if spec['split']=='train_candidate' else reserved;offset=len(pool);pool.extend(rows);line_data[line]=dict(work=spec['work'],split_group=spec['group'],source_split=spec['split'],domain=spec['domain'],original_unfolded_events=events,resolved_events=resolved,tie_chains=chains,original_unfolded_stream=matches[0],original_voice_id=ids[matches[0]],zero_duration_layout_anchors=zero,source_sha256=sha(raw),isolated_midi_sha256=sha(bm.read_bytes()),wrapper_prelude=prelude,wrapper_postlude=postlude)
     if spec['split']=='evaluation_reserved':
      eligible=[i for i,r in enumerate(rows) if sum(t['pitch'] is not None for t in r['observed'])>=8 and len(rows)-i>=32]
      for i in sorted({eligible[(len(eligible)-1)*q//4] for q in [1,2,3]}) if eligible else []:roster.append(dict(record_index=offset+i,line=line,work=spec['work'],split_group=spec['group'],source_future_attacks=len(rows)-i))
     item.update(eligible=True,records=len(rows),resolved_ties=len(chains),source_attack_count=len(midi['notes']),observed_phase_resets=len(resets),original_unfolded_stream=matches[0]);print('LINE',spec['slug'],variable,item,flush=True)
    except (ValueError,AssertionError,subprocess.CalledProcessError) as error:item['reason']=str(error) or type(error).__name__;print('REJECT',spec['slug'],variable,item['reason'],flush=True)
    report['lines'].append(item)
  except (ValueError,AssertionError,subprocess.CalledProcessError) as error:report['error']=str(error) or type(error).__name__;print('SOURCE_REJECT',spec['slug'],report['error'],flush=True)
  reports.append(report)
 archive=ROOT/'training/research-archives/complete-lines-v119';archive.mkdir(exist_ok=True);hashes={}
 for name,rows in [('train-candidate',train),('reserved-evaluation',reserved)]:
  raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows).encode();file=archive/(name+'-records.jsonl.gz')
  if file.exists():assert gzip.decompress(file.read_bytes())==raw
  else:file.write_bytes(gzip.compress(raw,mtime=0))
  hashes[name]=sha(raw)
 datafile=BASE/'notation-lines.json';datafile.write_text(json.dumps(dict(lines=line_data,optimizer_updates=0,training_admitted=False),separators=(',',':'))+'\n');ev=ROOT/'training/evaluation-reserved/boismortier-op40-v119';ev.mkdir(exist_ok=True);(ev/'protocol.json').write_text(json.dumps(dict(collection='BoismortierJBd:Op40:complete-collection',canonical_work_prefix='BoismortierJBd:Op40:',source_path_prefix='ftp/BoismortierJBd/O40/',split_group='BoismortierJBd:Op40:complete-collection',note_order='compiler_unfolded_explicit_repeats',scope='All collection sonatas/voices/editions stay reserved; one sonata/eightwhole voices is one heldout work/group, not eightindependent pieces. Raw score/source-first roster frozen before any model outputs.',parent_protocol_sha256=sha((BASE/'protocol.json').read_bytes()),source_records_sha256=hashes['reserved-evaluation'],optimizer_updates=0,training_admitted=False),indent=2)+'\n');(ev/'roster.json').write_text(json.dumps(dict(roster=roster,source_records_sha256=hashes['reserved-evaluation'],models_loaded=False),indent=2)+'\n')
 summary=dict(status='SOURCE_ONLY_COMPILER_REPEAT_ORDER_REVIEW',protocol_sha256=sha((BASE/'protocol.json').read_bytes()),sources=reports,train_candidate_records=len(train),reserved_records=len(reserved),train_candidate_lines=sum(x['source_split']=='train_candidate' for x in line_data.values()),reserved_lines=sum(x['source_split']=='evaluation_reserved' for x in line_data.values()),reserved_prefixes=len(roster),source_record_sha256=hashes,notation_sha256=sha(datafile.read_bytes()),optimizer_updates=0,models_loaded=False,training_admitted=False,installed=False,limitations='No rawsource notes selected by pitch or cropped. Whole named movements/parts only, exact compiler-executed repeats rather than file order. MIDIidentity proves observer did not alter a score, not edition/composition/performance quality. Unencoded barline/text returns remain wholly quarantined. Fresh Boismortier is a duet/onework, not independent solo/style certification. No ENDtargets or new trained weights.');(ROOT/'training/reports/complete-lines-v119-sources.json').write_text(json.dumps(summary,indent=2)+'\n');print('CANDIDATE',len(train),'RESERVED',len(reserved),'PREFIXES',len(roster),flush=True)
if __name__=='__main__':main()
