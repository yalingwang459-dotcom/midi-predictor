#!/usr/bin/env python3
"""Source-grounded two-section repeat execution; preserve original scores and exact witnesses."""
import copy,gzip,hashlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lilypond
from training.barline_repeat_execution import execute_two_section_bars
from training.source_repeat_execution import unfold_scores
from training.source_repeat_markers import code_mask
from training.notation_events import source_sections
from training.tied_notation import resolve_ties
from training.grace_notation import next_attack_rows
from training.observed_meter import timing_trace
from training.score_reference import read_monophonic_midi
BASE=ROOT/'training/source-candidates/barline-execution-v120';REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
SPECS=[dict(slug='quantz-allegro',work='QuantzJJ:Allegro:GieddesI17',group='QuantzJJ:GieddesI17:mu6310.0860',directory='ftp/QuantzJJ/Allegro/',entry='Allegro.ly',files=['Allegro.ly'],definition_file='Allegro.ly',variables=['staffFlute','staffCello'],train_voice='staffFlute',domain='flute_with_basso_continuo',staff_expression=True),dict(slug='devienne-op71',work='DevienneF:Op71:Sonata5:Allegro',group='DevienneF:Op71:Sonata5:all-editions',directory='ftp/DevienneF/O71/Sonata5-1-Allegro/Sonata5-1-Allegro-lys/',entry='Sonata5-1-Allegro.ly',files=['Sonata5-1-Allegro.ly','common.ly'],definition_file='common.ly',variables=['oboe','bassoon'],train_voice='oboe',domain='oboe_with_bassoon',staff_expression=False)]
def sha(b):return hashlib.sha256(b).hexdigest()
def helper():
 s=importlib.util.spec_from_file_location('p112',ROOT/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def music_signature(events):
 return [(e['kind'],e['onset_quarters'],e['grace_offset_quarters'],e['pitch_midi'],e['duration_quarters']) for e in events if e['kind'] in ['note','rest','skip','multirest','tie']]
def expected_repeats(events):
 sections=source_sections(events)
 if len(sections)!=2 or sections[0]['boundary_mark'] not in (':..:',':|:') or sections[1]['boundary_mark'] not in (':|',':|.'):raise ValueError('Expected two exact positive repeat sections')
 cursor=Fraction(0);result=[]
 for section in sections:
  for _ in range(2):
   for e in section['events']:
    if e['kind'] in ['note','rest','skip','multirest','tie']:
     n=copy.deepcopy(e);n['onset_quarters']=str(Fraction(e['onset_quarters'])-Fraction(section['start_quarters'])+cursor);result.append(n)
   cursor+=Fraction(section['duration_quarters'])
 return result,sections

def main():
 BASE.mkdir(exist_ok=True);protocol=dict(revision=REV,sources=SPECS,compiler_profiles={'quantz-allegro':'LilyPond2.25.12','devienne-op71':'LilyPond2.24.3stable; official conversion target2.24.3after2.25.12signal11'},rule='Only one initial implicit-start repeated section, one literal double-repeat boundary(:..:or:|:), one final closing repeat(:|.or:|), no other repeat/alternative/return commands or music after final marker. Standard two passes each. Insert-only complete original relative-body segments, including marker strings; explicit LilyPondvolta2andunfoldRepeats execute them. All original notes/rests/graces/ties remain. Require independent original-section S1S1S2S2witness, exact clocks, full-score/isolated-voice identity. Never infer DaCapo/Fine order.',partition='Both works TRAINcandidate only; all v112/BoismortierOp40reserved identities excluded. Original named primary flute/oboe only train, companion roles retained for evidence. No highest-note extraction or cropped good fragments. All editions of each canonical work/group stay together.',optimizer_updates=0,installed=False);pf=BASE/'protocol.json'
 if pf.exists():assert json.loads(pf.read_text())==protocol
 else:pf.write_text(json.dumps(protocol,indent=2)+'\n')
 m=helper();run=ROOT/'training/runs/barline-execution-v120';run.mkdir(parents=True,exist_ok=True);allrows=[];linedata={};reports=[]
 for spec in SPECS:
  folder=BASE/spec['slug'];original=folder/'original';converted=folder/'converted';executed=folder/'executed';original.mkdir(parents=True,exist_ok=True);converted.mkdir(exist_ok=True);executed.mkdir(exist_ok=True);workrun=run/spec['slug'];workrun.mkdir(exist_ok=True);report=dict(**{k:v for k,v in spec.items() if k!="files"},source_filenames=spec["files"],files=[],execution=[],eligible=False,error=None)
  compiler=str(lilypond.executable()) if spec['slug']=='quantz-allegro' else '/workspace/lilypond-stable-2243/lilypond-binaries/bin/lilypond'
  report['compiler_version']=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
  def compile_source(text,path,out,include,events=None):
   written=m.add_observer(text,events.resolve()) if events else text
   if path.exists():assert path.read_text()==written
   else:path.write_text(written)
   log=path.with_suffix('.log')
   if not (log.exists() and 'compilation successfully completed' in log.read_text()):
    with log.open('w') as f:result=subprocess.run([compiler,'-I',str(include.resolve()),'-dno-print-pages','-o',str(out.resolve()),str(path.resolve())],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise ValueError('Compile failed('+str(result.returncode)+'): '+str(log))
  try:
   for name in spec['files']:
    raw=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',REV+':'+spec['directory']+name]);file=original/name
    if file.exists():assert file.read_bytes()==raw
    else:file.write_bytes(raw)
    c=subprocess.run([str(lilypond.executable('convert-ly'))]+(['--to=2.24.3'] if spec['slug']=='devienne-op71' else [])+[str(file.resolve())],capture_output=True,check=True);(converted/name).write_bytes(c.stdout);(workrun/(name+'.convert.log')).write_bytes(c.stderr);report['files'].append(dict(path=spec['directory']+name,source_sha256=sha(raw),converted_sha256=sha(c.stdout)));(executed/name).write_bytes(c.stdout)
   text=(converted/spec['entry']).read_text();compile_source(text,workrun/'original-baseline.ly',workrun/'original-baseline',converted);compile_source(text,workrun/'original-observed.ly',workrun/'original-observed',converted,workrun/'original.tsv');assert m.equal_midi(workrun/'original-baseline.midi',workrun/'original-observed.midi');old,_,zero=m.export(workrun/'original.tsv');assert len([e for e in old.values() if any(x['kind']=='note' for x in e)])==2;report['original_zero_layout_anchors']=zero
   body=(executed/spec['definition_file']).read_text()
   for variable in spec['variables']:body,evidence=execute_two_section_bars(body,variable);report['execution'].append(evidence)
   (executed/spec['definition_file']).write_text(body);roottext=(executed/spec['entry']).read_text();expanded,n=unfold_scores(roottext);assert n==1;compile_source(expanded,workrun/'executed-baseline.ly',workrun/'executed-baseline',executed);compile_source(expanded,workrun/'executed-observed.ly',workrun/'executed-observed',executed,workrun/'executed.tsv');assert m.equal_midi(workrun/'executed-baseline.midi',workrun/'executed-observed.midi');new,_,zero=m.export(workrun/'executed.tsv');report['executed_zero_layout_anchors']=zero;witnesses=[]
   for sid,events in old.items():
    if not any(e['kind']=='note' for e in events):continue
    expected,sections=expected_repeats(events);matches=[j for j,e in new.items() if music_signature(e)==music_signature(expected)];assert len(matches)==1,'Compiler unfolded order differs from original complete S1S1S2S2witness';witnesses.append(dict(original_stream=sid,executed_stream=matches[0],sections=[{k:v for k,v in s.items() if k!='events'} for s in sections],all_music_events_accounted=True))
   assert len(witnesses)==2;report['whole_voice_section_witnesses']=witnesses
   mask=code_mask(roottext);first=re.search(r'\\(?:book|score)\s*\{',mask);prefix=roottext[:first.start()];variable=spec['train_voice'];line=spec['slug']+':'+variable;music='\\'+variable if spec['staff_expression'] else '\\new Staff \\new Voice = "barline-whole-source" { \\'+variable+' }';wrapper=prefix+'\n\\score { \\unfoldRepeats '+music+' \\layout {} \\midi {} }\n';compile_source(wrapper,workrun/'primary-baseline.ly',workrun/'primary-baseline',executed);compile_source(wrapper,workrun/'primary-observed.ly',workrun/'primary-observed',executed,workrun/'primary.tsv');assert m.equal_midi(workrun/'primary-baseline.midi',workrun/'primary-observed.midi');streams,_,zero=m.export(workrun/'primary.tsv');voices=[e for e in streams.values() if any(x['kind']=='note' for x in e)];assert len(voices)==1;events=voices[0];match=[sid for sid,e in new.items() if m.music_signature(e)==m.music_signature(events)];assert len(match)==1;resolved,chains=resolve_ties(events);rows,tokens,trace=next_attack_rows(resolved,spec['work'],line,include_silence=True);midi=read_monophonic_midi(workrun/'primary-baseline.midi');assert [t['pitch'] for t in tokens if t['pitch'] is not None]==[n['pitch'] for n in midi['notes']];tv,sv,resets=timing_trace(tokens,trace)
   for row in rows:row.update(split_group=spec['group'],source_split='train_candidate',domain=spec['domain'],training_admitted=False,source_order='source_barline_two_passes_each_S1S1S2S2')
   allrows.extend(rows);linedata[line]=dict(work=spec['work'],split_group=spec['group'],domain=spec['domain'],original_executed_events=events,resolved_events=resolved,tie_chains=chains,full_score_executed_stream=match[0],primary_midi_sha256=sha((workrun/'primary-baseline.midi').read_bytes()),zero_layout_anchors=zero);report.update(eligible=True,records=len(rows),principal_voice=line,attack_count=len(midi['notes']),ties=len(chains),observed_phase_resets=len(resets));print('ELIGIBLE',spec['slug'],len(rows),'clock resets',len(resets),flush=True)
  except (AssertionError,ValueError,subprocess.CalledProcessError) as e:report['error']=str(e) or type(e).__name__;print('REJECT',spec['slug'],report['error'],flush=True)
  reports.append(report)
 archive=ROOT/'training/research-archives/barline-execution-v120';archive.mkdir(exist_ok=True);raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in allrows).encode();file=archive/'train-candidate-records.jsonl.gz'
 if file.exists():assert gzip.decompress(file.read_bytes())==raw
 else:file.write_bytes(gzip.compress(raw,mtime=0))
 nf=BASE/'notation-lines.json';nf.write_text(json.dumps(dict(lines=linedata,training_admitted=False,optimizer_updates=0),separators=(',',':'))+'\n');result=dict(status='SOURCE_ONLY_RESEARCH_ADMISSION_PENDING_INDEPENDENT_VERIFICATION',protocol_sha256=sha(pf.read_bytes()),sources=reports,records=len(allrows),eligible_works=[r['work'] for r in reports if r['eligible']],source_record_sha256=sha(raw),notation_sha256=sha(nf.read_bytes()),models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False);(ROOT/'training/reports/barline-execution-v120-sources.json').write_text(json.dumps(result,indent=2)+'\n');print('CANDIDATES',len(allrows),flush=True)
if __name__=='__main__':main()
