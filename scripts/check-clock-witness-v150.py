#!/usr/bin/env python3
"""Tiny parallel Timing/pickup witness before touching candidate metadata."""
import hashlib,importlib.util,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.deferred_notation_observer import deferred_observer_source

def main():
 s=importlib.util.spec_from_file_location('clockhelper150',ROOT/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);folder=ROOT/'training/research-archives/order-clock-v150/witness';folder.mkdir(parents=True,exist_ok=False)
 text='\\version "2.24.3"\n\\score { \\new Staff << \\new Voice = "notes" { c\'16 d\'4 e\'4 f\'4 g\'4 } \\new Voice = "clock" { \\time 2/2 \\partial 16 s16 s1 } >> \\layout {} \\midi {} }\n'
 m.compile_source(text,folder/'baseline.ly',folder/'baseline',folder);m.compile_source(text,folder/'eager.ly',folder/'eager',folder,folder/'eager.tsv');match=re.search(r'\\version\s+"[^"]+"',text);deferred=text[:match.end()]+'\n'+deferred_observer_source((folder/'deferred.tsv').resolve())+text[match.end():];m.compile_source(deferred,folder/'deferred.ly',folder/'deferred',folder)
 assert m.equal_midi(folder/'baseline.midi',folder/'eager.midi') and m.equal_midi(folder/'baseline.midi',folder/'deferred.midi');eager,_,_=m.export(folder/'eager.tsv');late,_,_=m.export(folder/'deferred.tsv');a=[e for v in eager.values() for e in v if e['kind']=='note'];b=[e for v in late.values() for e in v if e['kind']=='note'];assert len(a)==len(b)==5
 for x,y in zip(a,b):assert all(x[k]==y[k] for k in ['kind','pitch_midi','onset_quarters','duration_quarters','grace_offset_quarters'])
 assert a[0]['meter']==[4,4] and a[0]['bar_position_quarters']=='0';assert b[0]['meter']==[2,2] and b[0]['bar_position_quarters']=='-1/4'
 result=dict(baseline_eager_deferred_midi_exact=True,note_fields_unchanged=True,eager_first_note=a[0],deferred_first_note=b[0],meaning='Same-time parallel Timingproperty propagation, read at end of current timestep. No future note input or source phase guessed from later events.',optimizer_updates=0,models_queried=0,installed=False);(ROOT/'training/reports/clock-witness-v150.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
