#!/usr/bin/env python3
"""Complete explicitly named song melodies, kept distinct from unaccompanied sources."""
import argparse,gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond
from training.source_repeat_execution import unfold_scores
from training.source_repeat_markers import code_mask
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi
BASE=ROOT/'training/source-candidates/vocal-expansion-v120';REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
SPECS=[dict(slug='grieg-op5-no3',work='GriegE:Op5:No3',group='GriegE:Op5:collection',path='ftp/GriegE/O5/grieg-ich-liebe-dich/grieg-ich-liebe-dich.ly',variable='sopNotes',domain='accompanied_romantic_vocal_line'),dict(slug='foster-hardtimes',work='FosterSC:HardTimesComeAgainNoMore',group='FosterSC:HardTimes:all-arrangements',path='ftp/FosterSC/hardtimes/hardtimes.ly',variable='MEL',domain='accompanied_song_vocal_line')]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 global BASE,SPECS
 parser=argparse.ArgumentParser();parser.add_argument('--batch',choices=['initial','additional'],default='initial');args=parser.parse_args()
 if args.batch=='additional':
  BASE=ROOT/'training/source-candidates/vocal-expansion-v120-additional'
  SPECS=[dict(slug='foster-slumber',work='FosterSC:SlumberMyDarling',group='FosterSC:SlumberMyDarling:all-arrangements',path='ftp/FosterSC/slumber/slumber.ly',variable='MEL',domain='accompanied_song_vocal_line')]
 batchname='vocal-expansion-v120' if args.batch=='initial' else 'vocal-expansion-v120-additional'
 BASE.mkdir(exist_ok=True);protocol=dict(revision=REV,sources=SPECS,partition='Both whole named lead-vocal variables TRAINcandidate only, all editions/arrangements grouped. Not unaccompanied/solo quality labels. No high-note choice, cropping, invented cadences/ENDlabels, source retrieval or optimization. Original/full explicit-repeat-unfolded/whole-variable baseline-observer pairs required. Whole source lead voice must match uniquely, with exact clock/ties and monophonic MIDI.',optimizer_updates=0,installed=False);pf=BASE/'protocol.json'
 if pf.exists():assert json.loads(pf.read_text())==protocol
 else:pf.write_text(json.dumps(protocol,indent=2)+'\n')
 s=importlib.util.spec_from_file_location('p112',ROOT/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);run=ROOT/'training/runs'/batchname;run.mkdir(parents=True,exist_ok=True);rowsall=[];lines={};reports=[]
 for spec in SPECS:
  folder=BASE/spec['slug'];folder.mkdir(exist_ok=True);wr=run/spec['slug'];wr.mkdir(exist_ok=True);raw=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',REV+':'+spec['path']]);original=folder/Path(spec['path']).name
  if original.exists():assert original.read_bytes()==raw
  else:original.write_bytes(raw)
  c=subprocess.run([str(lilypond.executable('convert-ly')),str(original.resolve())],capture_output=True,check=True);(folder/'converted.ly').write_bytes(c.stdout);(wr/'convert.log').write_bytes(c.stderr);text=c.stdout.decode();report=dict(**spec,source_sha256=sha(raw),converted_sha256=sha(c.stdout),eligible=False,error=None);assert b'Public Domain' in raw
  try:
   m.compile_source(text,wr/'original-baseline.ly',wr/'original-baseline',folder);m.compile_source(text,wr/'original-observed.ly',wr/'original-observed',folder,wr/'original.tsv');before=sorted(wr.glob('original-baseline*.midi'));after=sorted(wr.glob('original-observed*.midi'));assert before and len(before)==len(after) and all(m.equal_midi(a,b) for a,b in zip(before,after));report['original_midi_pairs']=len(before);expanded,n=unfold_scores(text);report['original_score_blocks']=n;m.compile_source(expanded,wr/'unfolded-baseline.ly',wr/'unfolded-baseline',folder);m.compile_source(expanded,wr/'unfolded-observed.ly',wr/'unfolded-observed',folder,wr/'unfolded.tsv');before=sorted(wr.glob('unfolded-baseline*.midi'));after=sorted(wr.glob('unfolded-observed*.midi'));assert before and len(before)==len(after) and all(m.equal_midi(a,b) for a,b in zip(before,after));report['unfolded_midi_pairs']=len(before);full,ids,zero=m.export(wr/'unfolded.tsv');report['original_zero_layout_anchors']=zero;mask=code_mask(text);first=re.search(r'\\(?:book|score)\s*\{',mask);assert first;prefix=text[:first.start()];wrapper=prefix+'\n\\score { \\unfoldRepeats \\new Staff \\new Voice = "vocal-whole-source" { \\'+spec['variable']+' } \\layout {} \\midi {} }\n';m.compile_source(wrapper,wr/'primary-baseline.ly',wr/'primary-baseline',folder);m.compile_source(wrapper,wr/'primary-observed.ly',wr/'primary-observed',folder,wr/'primary.tsv');assert m.equal_midi(wr/'primary-baseline.midi',wr/'primary-observed.midi');ss,_,zero=m.export(wr/'primary.tsv');voices=[e for e in ss.values() if any(x['kind']=='note' for x in e)];assert len(voices)==1;events=voices[0];matches=[i for i,e in full.items() if m.music_signature(e)==m.music_signature(events)];assert len(matches)==1,'Whole source lead voice not unique/full-match';resolved,chains=resolve_ties(events);line=spec['slug']+':'+spec['variable'];rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);midi=read_monophonic_midi(wr/'primary-baseline.midi');assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in midi['notes']];tv,sv,resets=timing_trace(tokens,trace)
   for r in rows:r.update(split_group=spec['group'],source_split='train_candidate',domain=spec['domain'],training_admitted=False,source_order='compiler_unfolded_explicit_repeats')
   rowsall.extend(rows);lines[line]=dict(work=spec['work'],split_group=spec['group'],domain=spec['domain'],original_unfolded_events=events,resolved_events=resolved,tie_chains=chains,original_full_stream=matches[0],original_voice_id=ids[matches[0]],primary_midi_sha256=sha((wr/'primary-baseline.midi').read_bytes()),zero_layout_anchors=zero);report.update(eligible=True,line=line,records=len(rows),attack_count=len(midi['notes']),ties=len(chains),observed_phase_resets=len(resets));print('ELIGIBLE',spec['slug'],len(rows),flush=True)
  except (ValueError,AssertionError,subprocess.CalledProcessError) as e:report['error']=str(e) or type(e).__name__;print('REJECT',spec['slug'],report['error'],flush=True)
  reports.append(report)
 archive=ROOT/'training/research-archives'/batchname;archive.mkdir(exist_ok=True);raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rowsall).encode();file=archive/'train-candidate-records.jsonl.gz'
 if file.exists():assert gzip.decompress(file.read_bytes())==raw
 else:file.write_bytes(gzip.compress(raw,mtime=0))
 nf=BASE/'notation-lines.json';nf.write_text(json.dumps(dict(lines=lines,training_admitted=False,optimizer_updates=0),separators=(',',':'))+'\n');(ROOT/'training/reports'/(batchname+'-sources.json')).write_text(json.dumps(dict(status='SOURCE_ONLY_REVIEW_NOT_TRAINED',protocol_sha256=sha(pf.read_bytes()),sources=reports,records=len(rowsall),source_record_sha256=sha(raw),notation_sha256=sha(nf.read_bytes()),models_loaded=False,optimizer_updates=0,installed=False),indent=2)+'\n');print('CANDIDATES',len(rowsall),flush=True)
if __name__=='__main__':main()
