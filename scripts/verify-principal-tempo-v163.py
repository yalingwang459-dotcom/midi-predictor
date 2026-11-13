#!/usr/bin/env python3
"""Controlled source tempo transfer, no note or performance repair."""
import importlib.util,json,re,sys
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import read_staff_export
from training.tied_notation import resolve_ties

def load(name,file):
 spec=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 compiler=load('compiler163','scripts/prepare-fresh-evaluation-v112.py');verify=load('verify162','scripts/verify-principal-execution-v162.py');results=[]
 folder=ROOT/'training/research-archives/principal-tempo-v163'
 for opus in (40,50):
  source=ROOT/f'training/research-archives/principal-execution-v162/op{opus}';flute=(source/'converted/flauto.ly').read_text();tempo=re.findall(r'\\tempo\s+4\s*=\s*(\d+)',flute);assert tempo==['48']
  text=(source/'principal-baseline.ly').read_text();assert text.count('\\violinoprincipale')==1
  # Tempo belongs to Score in the full source, despite being declared in the flute file.
  text=text.replace('\\violinoprincipale','\\tempo 4 = '+tempo[0]+' \\violinoprincipale')
  out=folder/f'op{opus}-tempo48';compiler.compile_source(text,out.with_suffix('.ly'),out,source/'converted')
  full=verify.named_messages(source/'full-baseline.midi');part=verify.named_messages(out.with_suffix('.midi'));assert full==part
  streams,ids,_=read_staff_export(source/'principal.tsv');gaps=[]
  for stream,events in streams.items():
   try:resolved,_=resolve_ties(events)
   except ValueError:continue
   cursor=Fraction(0)
   music=sorted((e for e in resolved if e['kind'] in ('note','rest','skip','multirest')),key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters'])))
   for e in music:
    onset=Fraction(e['onset_quarters'])
    if onset!=cursor:
     gaps.append(dict(stream=stream,cursor=str(cursor),event=e));break
    if not e['is_grace']:cursor+=Fraction(e['duration_quarters'])
  results.append(dict(opus=opus,tempo_source='converted/flauto.ly: Score tempo 4=48',only_change='Transfer existing source Score tempo into isolated part wrapper',note_messages_exact=len(full),all_note_messages_equal=True,first_codec_gap_per_resolvable_stream=gaps))
 report=dict(works=results,training_ready=False,models_queried=0,optimizer_updates=0,installed=False,interpretation='v162 cross-part mismatch is removed by restoring existing Score tempo. Original witnesses remain unchanged. Grace offsets and late-start Voice contexts still need a causal encoding contract.')
 (ROOT/'training/reports/principal-tempo-v163.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
