#!/usr/bin/env python3
"""Actual Op.50 attack-order witness and independent event-prefix replay."""
import hashlib,json,sys
from fractions import Fraction
from pathlib import Path
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import read_staff_export
from training.causal_tie_attacks import causal_tie_attacks

def main():
 path=ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv';streams,ids,_=read_staff_export(path);assert len(streams)==1;events=streams[0];out=causal_tie_attacks(events)
 midi=ROOT/'training/research-archives/principal-tempo-v163/op50-tempo48.midi';file=mido.MidiFile(midi);tracks=[t for t in file.tracks if any(m.type=='track_name' and m.name=='five:' for m in t)];assert len(tracks)==1
 played=[m.note for m in tracks[0] if m.type=='note_on' and m.velocity>0];predicted=[out['tokens'][i]['pitch'] for i in out['attack_indices']];assert predicted==played
 # Prefixes physically remove exported events after the current observed moment.
 key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters']))
 count=0
 for index,event in enumerate(out['trace']):
  prefix=[e for e in events if key(e)<=key(event)]
  check=causal_tie_attacks(prefix);assert check['tokens']==out['tokens'][:index+1];count+=1
 notes=[e for e in out['trace'] if e['kind']=='note'];assert len(notes)==867;assert len(played)==852;assert len(out['continuation_indices'])==15;assert not out['pending_tie_at_prefix_end']
 report=dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),midi_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(),written_noteheads=len(notes),actual_midi_attacks=len(played),causal_attack_pitch_order_exact=True,tied_continuations=15,grace_attacks=sum(out['tokens'][i]['role']=='grace_attack' for i in out['attack_indices']),event_prefix_replays=count,continuations=[dict(token_index=i,event=out['trace'][i]) for i in out['continuation_indices']],training_ready=False,optimizer_updates=0,models_queried=0,installed=False,limits='Pitch/order equality does not establish grace performed onset or note-off/duration alignment. No training labels, split admission or musicality claim. Op40polyphony unsupported.')
 (ROOT/'training/reports/causal-ties-v165.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
