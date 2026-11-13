#!/usr/bin/env python3
"""Independent MIDI/TSV verification; repeat wrapper success is not note-order success."""
import csv,hashlib,json,re,sys
from fractions import Fraction
from pathlib import Path
import mido
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def midi(p):
 m=mido.MidiFile(p);tracks=[];ends=[]
 for track in m.tracks:
  tick=0;events=[]
  for msg in track:
   tick+=msg.time
   if msg.type in ('note_on','note_off'):events.append((tick,msg.type,msg.channel,msg.note,msg.velocity))
  tracks.append(events);ends.append(tick)
 return m.ticks_per_beat,tracks,Fraction(max(ends),m.ticks_per_beat)
def main():
 report=json.loads((ROOT/'training/reports/order-clock-v150.json').read_text());parent=json.loads((ROOT/'training/reports/form-candidate-v148.json').read_text());archive=ROOT/'training/research-archives/order-clock-v150';base=ROOT/'training/source-candidates/form-candidate-v148/original'
 for info in parent['source_files']:assert digest(ROOT/info['local_path'])==info['sha256']
 verified=0;changes=0;pairs=[]
 for r in report['movements']:
  mode=r['mode'];i=r['movement'];tsv=ROOT/r['tsv_path'];assert digest(tsv)==r['tsv_sha256'];assert digest(ROOT/r['midi_path'])==r['midi_sha256']
  rows=list(csv.reader(tsv.open(),delimiter='\t'));assert all(len(row)==13 for row in rows)
  bar=Fraction(r['expected_meter'][0]*4,r['expected_meter'][1]);phase=Fraction(r['initial_phase_quarters'])
  for row in rows:
   assert list(map(int,row[9:11]))==r['expected_meter']
   assert Fraction(row[5])%bar==(phase+Fraction(row[2]))%bar
  verified+=len(rows);changes+=r['native_note_clock_changes'] or 0
  a=midi(ROOT/r['midi_path']);b=midi(archive/mode/f'movement{i}-observed.midi');assert a==b
  if mode=='native':assert a==midi(ROOT/parent['movements'][i-1]['midi_path'])
 for i in range(1,9):
  a=midi(archive/'native'/f'movement{i}-baseline.midi');b=midi(archive/'unfolded'/f'movement{i}-baseline.midi');assert a[:2]==b[:2] and b[2]>a[2]
  original=(base/f'{i}-violin.ly').read_text();expanded=(archive/'unfolded-source'/f'{i}-violin.ly').read_text();assert expanded.count(' \\unfoldRepeats ')==1;assert expanded.replace(' \\unfoldRepeats ','')==original
  # Literal command evidence; original music body is untouched.
  music=(base/f'{i}.ly').read_text();assert (archive/'unfolded-source'/f'{i}.ly').read_text()==music
  assert not re.search(r'\\(?:repeat|alternative)\b',music)
  assert re.search(r'\\repeat\b',original)
  pairs.append(dict(movement=i,note_messages_identical=True,native_end_quarters=str(a[2]),wrapped_end_quarters=str(b[2]),performed_note_repeat_verified=False))
 out=dict(tsv_rows_checked=verified,native_note_clock_corrections=changes,observer_midi_pairs=16,prior_midi_pairs=8,original_files_verified=len(parent['source_files']),repeat_pairs=pairs,clock_verified=True,performed_order_verified=False,reason='Repeat constructs live in parallel Global timing music; wrapper repeats timing but leaves every note message unchanged. Longer track ends do not prove repeated note performance.',training_ready=False,models_queried=0,optimizer_updates=0)
 (ROOT/'training/reports/order-clock-v150-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
