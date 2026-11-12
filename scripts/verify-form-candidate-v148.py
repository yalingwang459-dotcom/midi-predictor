#!/usr/bin/env python3
"""Independent original-include recompilation and per-track all-note reconstruction."""
import gzip,hashlib,importlib.util,json,subprocess,sys
from collections import defaultdict
from pathlib import Path
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 source_path=ROOT/'training/reports/form-candidate-v148.json';source=json.loads(source_path.read_text());base=ROOT/'training/source-candidates/form-candidate-v148';protocol=json.loads((base/'protocol.json').read_text());assert sha((base/'protocol.json').read_bytes())==source['protocol_sha256'];event_path=ROOT/'training/reports/form-event-groups-v148.json';event_report=json.loads(event_path.read_text());assert event_report['source_report_sha256']==sha(source_path.read_bytes())
 for item in source['source_files']:
  raw=(ROOT/item['local_path']).read_bytes();assert sha(raw)==item['sha256'];assert raw==subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',protocol['revision']+':'+item['path']])
 original=(base/'original/solo-violin-partita-i.ly').read_text();expected=original
 for number,roman in enumerate(['I','II','III','IV','V','VI','VII','VIII'],1):
  old=f'{roman} = "{number}-" + \\instr + ".ly"';assert expected.count(old)==1;expected=expected.replace(old,f'{roman} = "{number}-violin.ly"',1)
 assert expected==(base/'adapted/solo-violin-partita-i.ly').read_text()
 for item in source['source_files']:
  name=Path(item['path']).name
  if name!='solo-violin-partita-i.ly':assert (base/'adapted'/name).read_bytes()==(ROOT/item['local_path']).read_bytes()
 helper=mod('independent_compile148','scripts/prepare-fresh-evaluation-v112.py');run=ROOT/'training/research-archives/form-candidate-v148/independent-movements';run.mkdir(exist_ok=True)
 compressed=(ROOT/event_report['raw_path']).read_bytes();assert sha(compressed)==event_report['raw_sha256'];raw=gzip.decompress(compressed);assert sha(raw)==event_report['raw_uncompressed_sha256'];groups=json.loads(raw);assert len(groups)==8;total=0
 for summary,data in zip(source['movements'],groups):
  i=summary['movement'];assert i==data['movement'];wrapper='\\version "2.24.3"\ninstr="violin"\ninstrument="Violin"\n\\include "header.ly"\n'+f'\\include "{i}-violin.ly"\n'
  helper.compile_source(wrapper,run/f'movement{i}.ly',run/f'movement{i}',base/'original');path=ROOT/summary['midi_path'];assert sha(path.read_bytes())==summary['midi_sha256'];assert helper.equal_midi(path,run/f'movement{i}.midi')
  notes=[];m=mido.MidiFile(path)
  # Independent per-track clocks, instead of exporter's merged-message pairing.
  for track in m.tracks:
   at=0;active={}
   for message in track:
    at+=message.time
    if message.type=='note_on' and message.velocity:
     key=message.channel,message.note;assert key not in active;active[key]=(at,message.velocity)
    elif message.type=='note_off' or message.type=='note_on' and not message.velocity:
     key=message.channel,message.note;assert key in active;start,velocity=active.pop(key);assert at>start;notes.append(dict(onset_tick=start,duration_tick=at-start,pitch=message.note,velocity=velocity,channel=message.channel))
   assert not active
  notes.sort(key=lambda n:(n['onset_tick'],n['channel'],n['pitch']));assert notes==data['notes'];assert len(notes)==summary['midi_note_attacks'];assert m.ticks_per_beat==data['ticks_per_quarter'];total+=len(notes)
  by_onset=defaultdict(list)
  for index,n in enumerate(notes):by_onset[n['onset_tick']].append(index)
  assert data['attack_groups']==[dict(onset_tick=t,note_indices=ids) for t,ids in sorted(by_onset.items())]
  mono=len({n['channel'] for n in notes})==1 and all(b['onset_tick']>=a['onset_tick']+a['duration_tick'] for a,b in zip(notes,notes[1:]));assert mono==summary['monophonic_eligible']
  merged=[];at=0
  for message in mido.merge_tracks(m.tracks):at+=message.time;merged.append(dict(tick=at,message=message.dict()))
  assert json.loads(json.dumps(merged))==data['merged_messages']
  print('VERIFIED MOVEMENT',i,'notes',len(notes),'independent MIDI exact',flush=True)
 assert total==event_report['total_notes']==4001 and event_report['strict_monophonic_accepted_movements']==[2,4,6] and not source['training_admitted'] and not event_report['training_admitted']
 output=dict(all_checks_passed=True,source_report_sha256=sha(source_path.read_bytes()),event_group_report_sha256=sha(event_path.read_bytes()),original_files_hash_checked=len(source['source_files']),independent_original_movement_recompiles=8,adapted_static_observer_comparison_pairs=16,all_midi_note_fields_checked=total,all_merged_messages_checked=True,include_adapter_only=True,original_unadapted_aggregator_compiles=False,performed_repeat_order_verified=False,phrase_labels_created=0,training_admitted=False,models_queried=0,optimizer_updates=0,installed=False,scope='19originals hash-match pinned source. Eight literal filename changes independently reconstructed; all other files identical. Every original movement compiled independently without the broken aggregator and MIDI-equal to adapted whole-source outputs. All4001notes and onset groups reconstructed per track. This does not establish phrase/voice labels, performed repeat order or musicality; all originals/chords remain intact.')
 (ROOT/'training/reports/form-candidate-v148-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
