"""Independently rebuild selected transfer trajectories at every accepted note."""
import gzip,json,sys
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,flags
from training.repertoire_midi_trial import admit_repertoire
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history
from training.attack_onset_delta import decode_onset_candidate
from training.native_continuation_probe import project_limit

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-loeillet-evaluation-v230.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-loeillet-evaluation-v230-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];assert p['optimizer_updates']==r['new_optimizer_updates']==0 and r['arban_reserved_model_queries']==0 and r['loeillet_case_model_probes']==144 and r['loeillet_raw_next_event_queries']==3456;lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));traces=[]
 for path,expected in r['trace_hashes'].items():
  assert sha(ROOT/path)==expected;traces.append(json.loads(gzip.decompress((ROOT/path).read_bytes())))
 counts=[];replayed=0
 for spec in p['models']:
  assert sha(ROOT/spec['path'])==spec['sha256'];v=spec['vocab'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);m.eval();trace=next(x for x in traces if x['label']==spec['label'] and x['seed']==spec['seed']);assert len(trace['cases'])==len(p['cases'])
  for row,case in zip(trace['cases'],p['cases']):
   assert row['case']==case['id'];assert {k:row[k] for k in flags(row['pitches'])}==flags(row['pitches']);assert row['cache_argmax_mismatches']==0
  with torch.inference_mode():
   for idx in sorted({0,len(p['cases'])//2,len(p['cases'])-1}):
    case=p['cases'][idx];expected=trace['cases'][idx];line=lines[case['line_index']];notes=[dict(n) for n in line['notes'][case['window_start']:case['source_index']+1]];events=[]
    for step in range(24):
     h=midi_note_history(notes,line['meter']);_,z=m.cache_init(h);classes=[int(t[0].argmax()) for t in z];e=h[-1]
     try:pred=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=False,pending_tie=True,onset_quarters=e['onset_quarters']),v['durations'],v['waits'],v['deltas'])
     except ValueError:break
     if pred['onset_quarters'] is None:break
     start=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
     if start<=notes[-1]['start_beat'] or start+duration>project_limit(line['meter']):break
     n=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=notes[-1]['velocity']);events.append(n);notes.append(n)
    assert events==expected['events'];replayed+=1
  rows=[x for x in trace['cases'] if x['requested_history']=='all'];counts.append(dict(label=spec['label'],seed=spec['seed'],cases=len(rows),complete24=sum(x['complete24'] for x in rows),flags={k:sum(x[k] for x in rows) for k in ['same4','same8','alternating8','constant_interval8','same_direction12']},overlap_cases=sum(x['overlap_events']>0 for x in rows),one_duration_cases=sum(x['duration_class_count']==1 for x in rows),one_onset_cases=sum(x['onset_class_count']==1 for x in rows)))
 authored=[]
 for c in p['cases']:
  if c['requested_history']!='all':continue
  line=lines[c['line_index']];pitches=[n['pitch'] for n in line['notes'][c['source_index']+1:c['source_index']+25]];authored.append(flags(pitches))
 out=dict(complete=True,report_sha256=sha(rp),model_and_trace_hashes_verified=True,full_rebuild_every_step_trajectories_reproduced=replayed,all_history_summary=counts,authored_source_next24_flags_diagnostic={k:sum(x[k] for x in authored) for k in authored[0]},authored_windows=len(authored),interpretation='Authored source windows are descriptive comparators, not unique correct continuations or standalone aesthetic judgments. Source futures used only here as evaluation, never generation or training.',optimizer_updates=0,arban_reserved_model_queries=0,loeillet_raw_next_event_queries=3456,music_quality_verified=False,promoted=False);(ROOT/'training/reports/studio-loeillet-evaluation-v230-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
