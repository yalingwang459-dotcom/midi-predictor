#!/usr/bin/env python3
"""Compile original source music slices against the frozen v151 traversal oracle."""
import hashlib,importlib.util,json,re,sys
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_music_slice import scheme_slicer,sliced_voice_expression
from training.source_repeat_markers import code_mask,closing_brace
from training.deferred_notation_observer import deferred_observer_source
from training.pitched_event_groups import read_pitched_event_groups

def main():
 spec=importlib.util.spec_from_file_location('executionhelper',ROOT/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
 base=ROOT/'training/source-candidates/form-candidate-v148/original';folder=ROOT/'training/research-archives/source-execution-v152';folder.mkdir(exist_ok=True);parent=json.loads((ROOT/'training/reports/global-traversal-v151.json').read_text());v148=json.loads((ROOT/'training/reports/form-candidate-v148.json').read_text());records=[]
 for i,roman in enumerate(['i','ii','iii','iv','v','vi','vii','viii'],1):
  r=parent['movements'][i-1];original=(base/f'{i}-violin.ly').read_text();mask=code_mask(original);m=re.search(r'(?m)^'+roman+r'ViolinGlobal\s*=\s*\{',mask);end=closing_brace(mask,m.end()-1);global_decl=original[m.start():end+1];voices=re.findall(r'\\context Voice=([A-Z]) \\([a-z]+[A-Z])',(base/f'{i}.ly').read_text());assert voices
  parts=[]
  for name,var in voices:parts.append('\\new Voice = "'+name+'" '+sliced_voice_expression(var,r['continuous_traversals']))
  tempo=re.search(r'\\tempo\s+4\s*=\s*(\d+)',original).group(1)
  text='\\version "2.24.3"\n'+scheme_slicer()+'\n\\include "'+str(i)+'.ly"\n'+global_decl+'\n\\score { \\new Staff << '+' '.join(parts)+' \\unfoldRepeats \\'+roman+'ViolinGlobal >> \\layout {} \\midi { \\tempo 4 = '+tempo+' } }\n'
  out=folder/f'full-movement{i}';h.compile_source(text,out.with_suffix('.ly'),out,base);tsv=folder/f'full-movement{i}.tsv';end=re.search(r'\\version\s+"[^"]+"',text).end();observed=text[:end]+'\n'+deferred_observer_source(tsv.resolve())+text[end:];h.compile_source(observed,folder/f'full-movement{i}-observed.ly',folder/f'full-movement{i}-observed',base);assert h.equal_midi(out.with_suffix('.midi'),folder/f'full-movement{i}-observed.midi')
  actual=read_pitched_event_groups(out.with_suffix('.midi'));native=read_pitched_event_groups(ROOT/v148['movements'][i-1]['midi_path']);expected=[]
  for mapped in r['projected_attack_map']:
   n=native['notes'][mapped['source_note_index']];expected.append((F(mapped['performed_onset']),n['pitch'],F(n['duration_tick'],native['ticks_per_quarter']),n['velocity']))
  got=[(F(n['onset_tick'],actual['ticks_per_quarter']),n['pitch'],F(n['duration_tick'],actual['ticks_per_quarter']),n['velocity']) for n in actual['notes']];expected.sort();got.sort();match=got==expected
  streams,ids,anchors=h.export(tsv);meter_match=all(e['meter']==[int(x) for x in re.search(r'\\time\s+(\d+)\s*/\s*(\d+)',original).groups()] for events in streams.values() for e in events)
  records.append(dict(movement=i,source_voices=voices,actual_attacks=len(got),expected_attacks=len(expected),all_attack_pitch_onset_duration_velocity_exact=match,observer_midi_exact=True,reported_meters_correct=meter_match,source_contexts=len(streams),midi_path=str(out.with_suffix('.midi').relative_to(ROOT)),midi_sha256=hashlib.sha256(out.with_suffix('.midi').read_bytes()).hexdigest(),tsv_path=str(tsv.relative_to(ROOT)),tsv_sha256=hashlib.sha256(tsv.read_bytes()).hexdigest(),training_ready=False))
  print(i,len(got),len(expected),'exact',match,'meter',meter_match,flush=True)
 out=dict(date='2026-11-13',parent_sha256=hashlib.sha256((ROOT/'training/reports/global-traversal-v151.json').read_bytes()).hexdigest(),movements=records,performed_note_order_verified=all(r['all_attack_pitch_onset_duration_velocity_exact'] and r['reported_meters_correct'] for r in records),training_ready=False,remaining_gates=['source-voice ambiguity contract on performed streams','causal full-context input encoding including non-note clock/control state','melodic-role scope and broader work coverage'],compiler_warnings_preserved=True,models_queried=0,optimizer_updates=0,training_admitted=False,installed=False,scope='Actual original Voice AST slices compiled; membership/timing gates separate from melody role and model context encoding.')
 (ROOT/'training/reports/source-execution-v152.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
