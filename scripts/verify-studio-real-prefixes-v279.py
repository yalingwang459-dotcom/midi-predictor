"""Independent roster reconstruction, model-event replay and all derived counts."""
import json,gzip,sys,hashlib
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha,flags
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.midi_observation import midi_note_history,runtime_window_notes
from training.relative_midi_model import RelativeMidiModel
from training.isolated_pitch_model import IsolatedPitchModel
from training.attack_onset_delta import decode_onset_candidate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-real-prefixes-v279.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-real-prefixes-v279-protocol.json';p=json.loads(pp.read_text());tp=ROOT/'training/research-archives/studio-real-prefixes-v279/traces.json.gz';assert sha(pp)==r['protocol_sha256'] and sha(tp)==r['trace_sha256'];traces=json.loads(gzip.decompress(tp.read_bytes()));old,dev,_=load_candidates(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));new=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));lines=old+admit_solo(ROOT)+admit_horn(ROOT)+vocal+new;groups=defaultdict(list)
 for li,l in enumerate(lines):
  if len(l['notes'])>=40:groups[l.get('group',l.get('work'))].append(li)
 assert len(groups)==len(p['roster'])==26
 for c,(group,ids) in zip(p['roster'],sorted(groups.items())):
  li=min(ids,key=lambda li:hashlib.sha256(f'real279|{group}|{li}'.encode()).hexdigest());assert c['group']==group and c['line']==li;l=lines[li];ns,origin=runtime_window_notes(l['notes'],15,16,l['meter']);assert ns==c['prefix'];ref=[dict(n,start_beat=float(Q(str(n['start_beat']))-Q(origin))) for n in l['notes'][16:40]];assert ref==c['reference'];assert c['reference_flags']==flags([n['pitch'] for n in ref])
 v=p['vocab'];native_events=0;source_decisions=0;summaries=[]
 for trace,summary in zip(traces,r['runs']):
  assert sha(ROOT/trace['path'])==trace['sha256'];base=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m=base if trace['kind']=='relative' else IsolatedPitchModel(base);m.load_state_dict(torch.load(ROOT/trace['path'],weights_only=False)['model']);m.eval();overlap=0;flagcounts=defaultdict(int);newcounts=defaultdict(int);complete=0;correct=0
  with torch.inference_mode():
   for result,c in zip(trace['cases'],p['roster']):
    assert result['case']==c['case'];notes=[dict(n) for n in c['prefix']];assert result['complete24']==(len(result['generated'])==24)
    for d,n in zip(result['decisions'],result['generated']):
     _,z=m.cache_init(midi_note_history(notes,c['meter']));classes=[int(a[0].argmax()) for a in z];assert classes==d['classes'];prob=z[0][0].softmax(-1);assert abs(float(prob[127])-d['p_repeat'])<2e-5;assert abs(float(prob[classes[0]])-d['p_selected'])<2e-5;event=decode_onset_candidate(classes,dict(pitch=notes[-1]['pitch'],is_grace=False,pending_tie=True,onset_quarters=str(Q(str(notes[-1]['start_beat'])))),v['durations'],v['waits'],v['deltas']);assert n['pitch']==event['pitch'] and n['start_beat']==float(Q(event['onset_quarters'])) and n['duration_beats']==float(Q(event['notated_duration_quarters']));overlap+=int(n['start_beat']<notes[-1]['start_beat']+notes[-1]['duration_beats']-1e-8);notes.append(n);native_events+=1
    generated_flags=flags([n['pitch'] for n in result['generated']]);assert generated_flags==result['flags'];assert {k:bool(v and not c['reference_flags'][k]) for k,v in generated_flags.items()}==result['new_vs_reference_flags'];complete+=result['complete24']
    for k in generated_flags:flagcounts[k]+=generated_flags[k];newcounts[k]+=result['new_vs_reference_flags'][k]
    factual=[n['pitch'] for n in c['prefix']]
    for d,target in zip(result['teacher_forced'],c['reference']):
     assert d['target_interval']==target['pitch']-factual[-1];correct+=d['predicted_interval']==d['target_interval'];factual.append(target['pitch']);source_decisions+=1
   assert complete==summary['complete24'] and correct==summary['source_pitch_correct']
   for k,value in summary['flag_counts'].items():assert value==flagcounts[k]
   for k,value in summary['new_vs_reference_counts'].items():assert value==newcounts[k]
  summaries.append(dict(seed=trace['seed'],arm=trace['arm'],overlapping_generated_attacks=overlap,generated_attacks=sum(len(c['generated']) for c in trace['cases'])))
 assert native_events==source_decisions==3744;assert r['maximum_native_probability_error']<2e-5
 out=dict(complete=True,frozen_train_groups_verified=26,all_roster_source_ids_prefixes_and_references_verified=True,raw_generated_events_independently_reproduced=native_events,source_decision_targets_verified=source_decisions,all_flag_counts_recomputed=True,overlap_diagnostics=summaries,optimizer_updates=0,music_quality_verified=False,installed=False)
 (ROOT/'training/reports/studio-real-prefixes-v279-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
