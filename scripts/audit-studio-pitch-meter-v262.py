"""Frozen true-repeat fidelity and user-relevant F5 self-feedback, no training."""
import json,gzip,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.pitch_meter_split import PitchMeterSplitModel
from training.source_pattern_transitions import transition_kind
from training.midi_observation import runtime_window_notes,midi_note_history
from training.probability_continuation_probe import probability_probe

def main():
 torch.set_num_threads(1);base=ROOT/'training/reports/studio-pitch-meter-v261.json';r=json.loads(base.read_text());v=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];horn=admit_horn(ROOT);selected=[(li,i,transition_kind([n['pitch'] for n in l['notes']],i)) for li,l in enumerate(horn) for i in range(len(l['targets'])) if transition_kind([n['pitch'] for n in l['notes']],i) in ('repeat_exit','repeat_continue')];assert len(selected)==62;folder=ROOT/'training/research-archives/studio-pitch-meter-v262';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-pitch-meter-v262-protocol.json';p=dict(date='2026-11-24',parent_sha256=sha(base),prefix_pair_protocol_sha256=sha(ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json'),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),source_history_length=16,F5_prefix_lengths=[1,4,12],F5_MIDI_pitch=77,greedy_steps=24,timing_contracts=['delta','gap'],design='Freeze all four v261final models, all62genuine four-same source continuation/exit positions, and three ordinary half-beat F5prefixes before queries. F5pitches reflect user report, with no assumed golden continuation or universal repeat limit. Primary unchanged delta decoder/rawargmax. Separate explicit nonoverlap gap-contract rollout, with onset=current observed duration plus predicted wait, as v246. Gap zero-overlap structural not learned quality. No pitch correction/reroll. Fixed source/meter counterfactuals are never runtime repairs. Source labels evaluate actual next pitch only, never condition runtime inputs. Reused finite TRAIN/probe diagnostic, not listening approval or installed Studio instrumentation.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 runs=[]
 with torch.inference_mode():
  for spec in r['runs']:
   path=ROOT/f"training/research-archives/studio-pitch-meter-v261/{spec['arm']}-{spec['seed']}-256.pt";assert sha(path)==spec['checkpoint_sha256'];m=PitchMeterSplitModel(len(v['durations']),len(v['waits']),len(v['deltas']),spec['arm']=='pitch_blind');m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();rows=[];probes=[]
   for li,i,kind in selected:
    l=horn[li];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);_,z=m.cache_init(midi_note_history(notes,l['meter']));probs=z[0][0].double().softmax(-1);interval=int(probs.argmax())-127;target=l['targets'][i]['pitch_interval'];rows.append(dict(line=l['line'],position=i,kind=kind,true_interval=target,modal_interval=interval,target_probability=float(probs[target+127]),probability_same=float(probs[127]),exact=interval==target))
   for length in p['F5_prefix_lengths']:
    for contract in p['timing_contracts']:
     prefix=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(length)];out=probability_probe(m,prefix,[4,4],v,'greedy',timing_contract=contract);assert out['cache_argmax_mismatches']==out['sampling_cache_mismatches']==0;probes.append(dict(prefix_length=length,timing_contract=contract,**out))
   summary=[]
   for kind in ('repeat_exit','repeat_continue'):
    xs=[x for x in rows if x['kind']==kind];summary.append(dict(kind=kind,positions=len(xs),exact=sum(x['exact'] for x in xs),modal_same_pitch=sum(x['modal_interval']==0 for x in xs),mean_target_probability=sum(x['target_probability'] for x in xs)/len(xs)))
   pair_source=json.loads((ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json').read_text());lookup={(x['line'],x['position']):x for x in rows};contrasts=[]
   for pair in pair_source['pairs']:
    a=pair_source['contexts'][pair['exit_context']];b=pair_source['contexts'][pair['continue_context']];e=lookup[(a['line'],a['source_position'])];c=lookup[(b['line'],b['source_position'])];contrasts.append(c['probability_same']-e['probability_same'])
   pair_summary=dict(pairs=len(contrasts),positive_repeat_probability_contrasts=sum(x>1e-6 for x in contrasts),negative_repeat_probability_contrasts=sum(x < -1e-6 for x in contrasts),mean_repeat_probability_contrast=sum(contrasts)/len(contrasts))
   trace=folder/f"{spec['arm']}-{spec['seed']}.json.gz";trace.write_bytes(gzip.compress(json.dumps(dict(source_rows=rows,F5_probes=probes),separators=(',',':')).encode(),mtime=0));runs.append(dict(arm=spec['arm'],seed=spec['seed'],checkpoint_sha256=spec['checkpoint_sha256'],trace_path=str(trace.relative_to(ROOT)),trace_sha256=sha(trace),source_summary=summary,pair_summary=pair_summary,F5_summary=[dict(prefix_length=x['prefix_length'],timing_contract=x['timing_contract'],overlap_events=x['overlap_events'],pitches=x['pitches'],same8=x['same8'],alternating8=x['alternating8'],same_direction12=x['same_direction12'],complete24=x['complete24'],stop=x['stop']) for x in probes]));print(spec['arm'],spec['seed'],summary,flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),runs=runs,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-pitch-meter-v262.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
