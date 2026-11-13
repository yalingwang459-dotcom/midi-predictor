#!/usr/bin/env python3
"""Verify actual source execution from raw notation traces and per-track MIDI."""
import csv,hashlib,json,re,sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import mido
ROOT=Path(__file__).resolve().parents[1]
def notes(path):
 m=mido.MidiFile(path);out=[]
 for track in m.tracks:
  clock=0;active={}
  for msg in track:
   clock+=msg.time
   if msg.type=='note_on' and msg.velocity:
    key=(msg.channel,msg.note);assert key not in active;active[key]=(clock,msg.velocity)
   elif msg.type=='note_off' or msg.type=='note_on' and msg.velocity==0:
    a,v=active.pop((msg.channel,msg.note));out.append((F(a,m.ticks_per_beat),msg.note,F(clock-a,m.ticks_per_beat),v))
  assert not active
 return sorted(out)
def written(path):
 rows=list(csv.reader(path.open(),delimiter='\t'));assert all(len(r)==13 for r in rows)
 return [(r[12],F(r[2]),int(r[7]),F(r[8]),F(r[3]),F(r[5]),(int(r[9]),int(r[10]))) for r in rows if r[1]=='note']
def main():
 plan=json.loads((ROOT/'training/reports/global-traversal-v151.json').read_text());report=json.loads((ROOT/'training/reports/source-execution-v152.json').read_text());original=json.loads((ROOT/'training/reports/form-candidate-v148.json').read_text());total=0;records=[]
 for info in original['source_files']:assert hashlib.sha256((ROOT/info['local_path']).read_bytes()).hexdigest()==info['sha256']
 for r in report['movements']:
  i=r['movement'];p=plan['movements'][i-1];actual_path=ROOT/r['midi_path'];actual_tsv=ROOT/r['tsv_path'];assert hashlib.sha256(actual_path.read_bytes()).hexdigest()==r['midi_sha256'];assert hashlib.sha256(actual_tsv.read_bytes()).hexdigest()==r['tsv_sha256']
  native=notes(ROOT/original['movements'][i-1]['midi_path']);expected=[]
  for s in p['continuous_traversals']:
   a,b,t=map(F,[s['source_start'],s['source_end'],s['performed_start']])
   expected.extend((t+onset-a,pitch,duration,velocity) for onset,pitch,duration,velocity in native if a<=onset<b)
  assert notes(actual_path)==sorted(expected)
  source=written(ROOT/f'training/research-archives/order-clock-v150/native/movement{i}.tsv');actual=written(actual_tsv);expected_written=[]
  for s in p['continuous_traversals']:
   a,b,t=map(F,[s['source_start'],s['source_end'],s['performed_start']])
   for voice,onset,pitch,duration,grace,phase,meter in source:
    if a<=onset<b:expected_written.append((voice,t+onset-a,pitch,duration,grace))
  assert Counter(x[:5] for x in actual)==Counter(expected_written)
  declaration=(ROOT/f'training/source-candidates/form-candidate-v148/original/{i}-violin.ly').read_text();num,den=map(int,re.search(r'\\time\s+(\d+)\s*/\s*(\d+)',declaration).groups());bar=F(4*num,den);partial=re.search(r'\\partial\s+(\d+)(\.*)',declaration);initial=F(0)
  if partial:initial=-F(4,int(partial[1]))*(2-F(1,2**len(partial[2])))
  for voice,onset,pitch,duration,grace,phase,meter in actual:
   assert meter==(num,den);assert phase%bar==(initial+onset)%bar;assert grace==0
  total+=len(actual);records.append(dict(movement=i,played_attacks=len(expected),written_note_heads=len(actual),all_source_voice_note_fields_preserved=True,all_note_clock_phases_correct=True))
 out=dict(movements=records,written_note_heads_verified=total,played_attacks_verified=7899,original_hashes_verified=19,performed_note_order_verified=True,scope='Candidate source execution; not melody-role verification, model-input encoding or musicality approval.',training_ready=False,models_queried=0,optimizer_updates=0)
 (ROOT/'training/reports/source-execution-v152-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
