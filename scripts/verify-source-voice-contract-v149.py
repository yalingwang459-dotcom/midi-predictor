#!/usr/bin/env python3
"""Independent TSV parsing, adjacency/ambiguity checks and immutable MIDI comparison."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 p=ROOT/'training/reports/source-voice-contract-v149.json';r=json.loads(p.read_text());protocol_path=ROOT/'training/reports/source-voice-contract-v149-protocol.json';assert sha(protocol_path.read_bytes())==r['protocol_sha256'];protocol=json.loads(protocol_path.read_text());parent_path=ROOT/'training/reports/form-candidate-v148.json';assert sha(parent_path.read_bytes())==protocol['source_report_sha256'];parent=json.loads(parent_path.read_text());helper=mod('verify_midi149','scripts/prepare-fresh-evaluation-v112.py');compressed=(ROOT/r['raw_path']).read_bytes();assert sha(compressed)==r['raw_sha256'];raw=gzip.decompress(compressed);assert sha(raw)==r['raw_uncompressed_sha256'];contexts=json.loads(raw);counts=Counter();all_notes=all_groups=all_links=0
 for movement in r['movements']:
  number=movement['movement'];folder=ROOT/'training/research-archives/source-voice-contract-v149';tsv=folder/f'movement{number}.tsv';assert sha(tsv.read_bytes())==movement['observer_tsv_sha256'];midi=folder/f'movement{number}-observed.midi';assert sha(midi.read_bytes())==movement['observer_midi_sha256'];original=next(a for a in parent['movements'] if a['movement']==number);assert helper.equal_midi(midi,ROOT/original['midi_path'])
  streams=defaultdict(list);voice_ids={};anchors=[]
  for line in tsv.read_text().splitlines():
   f=line.split('\t');assert len(f)==13;stream=int(f[0]);voice_ids[stream]=f[12]
   if f[1]=='skip' and Fraction(f[8])==0:anchors.append(dict(stream=stream,onset=f[2],grace_offset=f[3]));continue
   pitch=Fraction(f[7]);streams[stream].append(dict(kind=f[1],onset_quarters=str(Fraction(f[2])),grace_offset_quarters=str(Fraction(f[3])),is_grace=Fraction(f[3])!=0,bar_number=int(f[4]),bar_position_quarters=str(Fraction(f[5])),bar_grace_position_quarters=str(Fraction(f[6])),pitch_midi=int(pitch) if f[1]=='note' and pitch.denominator==1 else None,pitch_semitone_value=str(pitch) if f[1]=='note' else None,duration_quarters=str(Fraction(f[8])),meter=[int(f[9]),int(f[10])],mark=f[11]))
  assert anchors==movement['zero_duration_layout_anchors'];records=[c for c in contexts if c['movement']==number];assert {c['source_stream'] for c in records}==set(streams)
  for c in records:
   stream=c['source_stream'];events=streams[stream];contract=c['contract'];assert c['source_voice_id']==voice_ids[stream] and contract['raw_events']==events;group_map=defaultdict(list);ties=set()
   for i,event in enumerate(events):
    key=(Fraction(event['onset_quarters']),Fraction(event['grace_offset_quarters']))
    if event['kind']=='note':group_map[key].append(i);all_notes+=1
    elif event['kind']=='tie':ties.add(key)
   keys=sorted(group_map);assert len(keys)==len(contract['groups'])==len(contract['links']);orphan=ties-set(keys);assert contract['unmatched_tie_moments']==[list(map(str,k)) for k in sorted(orphan)];continuation=set()
   for index,key in enumerate(keys):
    if key not in ties:continue
    if index+1<len(keys):continuation.add(keys[index+1])
    continuation.update((key[0]+Fraction(events[i]['duration_quarters']),Fraction(0)) for i in group_map[key])
   for index,key in enumerate(keys):
    g=contract['groups'][index];ids=group_map[key];assert g['note_event_indices']==ids and g['pitches']==[events[i]['pitch_midi'] for i in ids] and g['written_durations']==[events[i]['duration_quarters'] for i in ids];assert g['onset_quarters']==str(key[0]) and g['grace_offset_quarters']==str(key[1]);assert g['has_tie_marker']==(key in ties) and g['possibly_tied_continuation']==(key in continuation);all_groups+=1
    link=contract['links'][index];assert link['current_group']==index;target=None;gap=None
    if index==len(keys)-1:status='no_further_observed_source_group';assert link['next_group'] is None
    else:
     assert link['next_group']==index+1;next_key=keys[index+1];left=[events[i] for i in ids];right=[events[i] for i in group_map[next_key]]
     if orphan:status='unsupported_unmatched_tie_marker'
     elif any(e['is_grace'] or Fraction(e['grace_offset_quarters'])!=0 for e in left+right):status='unsupported_grace_timing'
     elif key in ties or next_key in ties or key in continuation or next_key in continuation:status='unsupported_tie_region'
     elif len(left)>1:status='unsupported_current_multi_pitch'
     elif len(right)>1:status='ambiguous_next_multi_pitch'
     elif any(not isinstance(e['pitch_midi'],int) or not 0<=e['pitch_midi']<=127 for e in left+right):status='unsupported_non_midi_pitch'
     elif left[0]['meter']!=right[0]['meter']:status='unsupported_meter_transition'
     else:
      diff=next_key[0]-key[0]-Fraction(left[0]['duration_quarters'])
      if diff<0:status='unsupported_overlap'
      else:status='unique_source_voice_link';target=right[0]['pitch_midi'];gap=str(diff)
    assert link['status']==status and link['pitch_target']==target and link['gap_target']==gap;counts[status]+=1;all_links+=1
   entry=next(a for a in movement['source_contexts'] if a['source_stream']==stream);assert entry['status_counts']==dict(Counter(l['status'] for l in contract['links'])) and entry['raw_events']==len(events)
  print('VERIFIED SOURCE VOICES',number,len(records),flush=True)
 assert dict(counts)==r['status_counts'] and all_notes==r['all_source_note_events_preserved'] and all_groups==r['notated_group_count'] and all_links==all_groups
 assert r['training_rows_exported']==r['models_queried']==r['optimizer_updates']==0 and not r['melodic_role_verified'] and not r['performed_order_verified']
 out=dict(all_checks_passed=True,report_sha256=sha(p.read_bytes()),independent_tsv_contexts=len(contexts),source_note_events_checked=all_notes,notated_groups_checked=all_groups,source_links_checked=all_links,observer_baseline_midi_pairs=8,status_counts=dict(counts),scope='All TSVevents independently reconstructed, all adjacent source-voice links/nullable pitch+gap targets checked without calling source_voice_contract; every note member conserved, no voice switching, chord pitch choice, source skipping, ENDfabrication or predictor query. Source identity does not establish melodic role or performed-order training readiness.',models_queried=0,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/source-voice-contract-v149-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
