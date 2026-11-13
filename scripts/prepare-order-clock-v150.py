#!/usr/bin/env python3
"""Compiler-executed source repeats and same-timestep notation-clock audit."""
import gzip,hashlib,importlib.util,json,re,shutil,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.named_score_unfold import unfold_named_score
from training.deferred_notation_observer import deferred_observer_source
from training.source_repeat_markers import code_mask
from training.pitched_event_groups import read_pitched_event_groups
from training.source_voice_contract import source_voice_contract

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 parent_path=ROOT/'training/reports/form-candidate-v148.json';parent=json.loads(parent_path.read_text());old_path=ROOT/'training/reports/source-voice-contract-v149.json';old=json.loads(old_path.read_text());witness_path=ROOT/'training/reports/clock-witness-v150.json';assert json.loads(witness_path.read_text())['note_fields_unchanged'];base=ROOT/'training/source-candidates/form-candidate-v148/original';archive=ROOT/'training/research-archives/order-clock-v150';assert (archive/'witness').exists();copies=archive/'unfolded-source';copies.mkdir(exist_ok=False)
 for info in parent['source_files']:
  path=ROOT/info['local_path'];assert sha(path.read_bytes())==info['sha256'];shutil.copy2(path,copies/path.name)
 romans=['i','ii','iii','iv','v','vi','vii','viii'];edits=[]
 for i,roman in enumerate(romans,1):
  path=copies/f'{i}-violin.ly';original=path.read_text();expanded=unfold_named_score(original,roman+'ViolinStaff');assert expanded.replace(' \\unfoldRepeats ','')==original;path.write_text(expanded);edits.append(dict(movement=i,source_file=f'{i}-violin.ly',staff=roman+'ViolinStaff',original_sha256=sha(original.encode()),expanded_sha256=sha(expanded.encode())))
 protocol=dict(experiment='v150 compiler repeat execution and same-timestep clock',date='2026-11-13',source_parent_sha256=sha(parent_path.read_bytes()),old_voice_report_sha256=sha(old_path.read_bytes()),clock_witness_sha256=sha(witness_path.read_bytes()),score_edits=edits,selection='All8whole movements, all source contexts. Original files unchanged. Only prepend unfoldRepeats to reviewed named Staff expression in separate copies; compiler executes explicit repeats/alternatives.',observer='Queue current timestep events and read metadata at stop-translation-timestep after parallel context propagation. Pitch/duration/onset/grace event fields preserved, no next timestep consulted.',scope='Source/compiler performance-order evidence, not a recording or full expressive rendering. No source pitch selection, chord removal, invented phrase label or new model query. Original source-role and training-admission gates remain separate.',optimizer_updates=0,models_queried=0,training_admitted=False,installed=False)
 pp=ROOT/'training/reports/order-clock-v150-protocol.json';assert not pp.exists();pp.write_text(json.dumps(protocol,indent=2)+'\n');helper=mod('helper150','scripts/prepare-fresh-evaluation-v112.py');all_contexts=[];reports=[]
 for mode in ['native','unfolded']:
  include=base if mode=='native' else copies
  for source in parent['movements']:
   i=source['movement'];folder=archive/mode;folder.mkdir(exist_ok=True);wrapper='\\version "2.24.3"\ninstr="violin"\ninstrument="Violin"\n\\include "header.ly"\n'+f'\\include "{i}-violin.ly"\n';baseline=folder/f'movement{i}-baseline';observed=folder/f'movement{i}-observed';tsv=folder/f'movement{i}.tsv'
   helper.compile_source(wrapper,baseline.with_suffix('.ly'),baseline,include);end=re.search(r'\\version\s+"[^"]+"',wrapper).end();instrumented=wrapper[:end]+'\n'+deferred_observer_source(tsv.resolve())+wrapper[end:];helper.compile_source(instrumented,observed.with_suffix('.ly'),observed,include);assert helper.equal_midi(baseline.with_suffix('.midi'),observed.with_suffix('.midi'))
   if mode=='native':assert helper.equal_midi(ROOT/source['midi_path'],baseline.with_suffix('.midi'))
   streams,ids,anchors=helper.export(tsv);source_contexts=[];native_clock_changes=0
   if mode=='native':
    old_tsv=ROOT/f'training/research-archives/source-voice-contract-v149/movement{i}.tsv';before,before_ids,_=helper.export(old_tsv);assert ids==before_ids and streams.keys()==before.keys()
    for stream,events in streams.items():
     assert len(events)==len(before[stream])
     for a,b in zip(before[stream],events):
      assert {k:v for k,v in a.items() if k not in ['meter','bar_number','bar_position_quarters','bar_grace_position_quarters']}=={k:v for k,v in b.items() if k not in ['meter','bar_number','bar_position_quarters','bar_grace_position_quarters']}
      native_clock_changes+=a['kind']=='note' and any(a[k]!=b[k] for k in ['meter','bar_position_quarters','bar_grace_position_quarters'])
   all_events=[e for events in streams.values() for e in events];notes=[e for e in all_events if e['kind']=='note'];assert not any(e['is_grace'] for e in notes),'Grace performance alignment requires separate review';meters={tuple(e['meter']) for e in all_events};clock_errors=[];mask=code_mask((base/f'{i}-violin.ly').read_text());time_commands=re.findall(r'\\time\s+(\d+)\s*/\s*(\d+)',mask);assert len(set(time_commands))==1;expected_meter=tuple(map(int,time_commands[0]));partials=re.findall(r'\\partial\s+(\d+)(\.*)',mask);initial_partial=Fraction(0)
   if partials:
    den,dots=partials[0];initial_partial=Fraction(4,int(den))*(2-Fraction(1,2**len(dots)))
   if meters!={expected_meter}:clock_errors.append(dict(kind='meter',reported=list(meters),expected=expected_meter))
   bar=Fraction(expected_meter[0]*4,expected_meter[1]);initial_phase=(-initial_partial)%bar;by_moment=defaultdict(set)
   for e in all_events:
    phase=Fraction(e['bar_position_quarters'])%bar;expected=(initial_phase+Fraction(e['onset_quarters']))%bar
    if phase!=expected:clock_errors.append(dict(kind='phase',onset=e['onset_quarters'],reported=str(phase),expected=str(expected),source_kind=e['kind']))
    by_moment[(e['onset_quarters'],e['grace_offset_quarters'])].add((tuple(e['meter']),str(phase)))
   for key,states in by_moment.items():
    if len(states)>1:clock_errors.append(dict(kind='same_time_disagreement',moment=key,states=list(states)))
   played=read_pitched_event_groups(baseline.with_suffix('.midi'));attack_keys={(Fraction(n['onset_tick'],played['ticks_per_quarter']),n['pitch']) for n in played['notes']};written_keys={(Fraction(e['onset_quarters']),e['pitch_midi']) for e in notes};missing_midi=[list(k) for k in attack_keys-written_keys];unexplained=[];held=0
   for e in notes:
    key=Fraction(e['onset_quarters']),e['pitch_midi']
    if key in attack_keys:continue
    if any(n['pitch']==e['pitch_midi'] and Fraction(n['onset_tick'],played['ticks_per_quarter'])<key[0]<Fraction(n['onset_tick']+n['duration_tick'],played['ticks_per_quarter']) for n in played['notes']):held+=1
    else:unexplained.append(e)
   assert not missing_midi and not unexplained,'Written/played onset coverage mismatch'
   for stream,events in streams.items():
    contract=source_voice_contract(events);all_contexts.append(dict(mode=mode,movement=i,title=source['title'],source_stream=stream,source_voice_id=ids[stream],contract=contract));source_contexts.append(dict(source_stream=stream,source_voice_id=ids[stream],raw_events=len(events),note_events=sum(e['kind']=='note' for e in events),groups=len(contract['groups']),status_counts=dict(Counter(l['status'] for l in contract['links']))))
   record=dict(mode=mode,movement=i,title=source['title'],midi_path=str(baseline.with_suffix('.midi').relative_to(ROOT)),midi_sha256=sha(baseline.with_suffix('.midi').read_bytes()),tsv_path=str(tsv.relative_to(ROOT)),tsv_sha256=sha(tsv.read_bytes()),observer_midi_exact=True,played_attacks=len(played['notes']),written_note_events=len(notes),written_nonattack_inside_played_holds=held,unmatched_played_attacks=0,unexplained_written_notes=0,expected_meter=list(expected_meter),declared_initial_partial_quarters=str(initial_partial),initial_phase_quarters=str(initial_phase),clock_errors=clock_errors,native_note_clock_changes=native_clock_changes if mode=='native' else None,zero_duration_layout_anchors=anchors,source_contexts=source_contexts);reports.append(record);print(mode,i,'played',len(played['notes']),'written',len(notes),'held',held,'clockerrors',len(clock_errors),'changed',native_clock_changes,flush=True)
 raw=json.dumps(all_contexts,separators=(',',':')).encode();data=archive/'all-contexts.json.gz';data.write_bytes(gzip.compress(raw,mtime=0));out=dict(protocol_sha256=sha(pp.read_bytes()),raw_path=str(data.relative_to(ROOT)),raw_sha256=sha(data.read_bytes()),raw_uncompressed_sha256=sha(raw),movements=reports,all_clock_checks_passed=all(not r['clock_errors'] for r in reports),all16observer_midi_exact=True,all8native_midi_equal_prior=True,source_repeat_scope='Compiler-executed explicit timing repeats only; actual pitched repeat traversal not verified.',performed_order_verified=False,training_ready=False,repeat_realization='FAILED: timing expands, all pitched MIDI messages remain unchanged',full_causal_context_encoding_verified=False,melodic_role_verified=False,training_admitted=False,models_queried=0,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/order-clock-v150.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
