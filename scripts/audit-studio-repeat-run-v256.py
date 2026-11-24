"""Frozen true-repeat fidelity and user-relevant F5 self-feedback, no training."""
import json,gzip,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.repeat_run_midi_model import RepeatRunMidiModel
from training.source_pattern_transitions import transition_kind
from training.midi_observation import runtime_window_notes,midi_note_history
from training.probability_continuation_probe import probability_probe

def main():
 torch.set_num_threads(1);base=ROOT/'training/reports/studio-repeat-run-v255.json';r=json.loads(base.read_text());v=json.loads((ROOT/'training/reports/studio-repeat-run-v255-protocol.json').read_text())['vocab'];horn=admit_horn(ROOT);selected=[(li,i,transition_kind([n['pitch'] for n in l['notes']],i)) for li,l in enumerate(horn) for i in range(len(l['targets'])) if transition_kind([n['pitch'] for n in l['notes']],i) in ('repeat_exit','repeat_continue')];assert len(selected)==62;folder=ROOT/'training/research-archives/studio-repeat-run-v256';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-repeat-run-v256-protocol.json';p=dict(date='2026-11-24',parent_sha256=sha(base),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),source_history_length=16,F5_prefix_lengths=[1,4,12],F5_MIDI_pitch=77,greedy_steps=24,design='Freeze all four v255final models, all62genuine four-same source continuation/exit positions, and three ordinary half-beat F5prefixes before queries. F5pitches reflect user report, with no assumed golden continuation or universal repeat limit. Unchanged delta decoder/rawargmax/no corrections/rerolls. Source labels evaluate actual next pitch only, never condition runtime inputs. Reused finite TRAIN/probe diagnostic, not listening approval or installed Studio instrumentation.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 runs=[]
 with torch.inference_mode():
  for spec in r['runs']:
   path=ROOT/f"training/research-archives/studio-repeat-run-v255/{spec['arm']}-{spec['seed']}-256.pt";assert sha(path)==spec['checkpoint_sha256'];m=RepeatRunMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),spec['arm']=='run_cue');m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();rows=[];probes=[]
   for li,i,kind in selected:
    l=horn[li];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);_,z=m.cache_init(midi_note_history(notes,l['meter']));probs=z[0][0].double().softmax(-1);interval=int(probs.argmax())-127;target=l['targets'][i]['pitch_interval'];rows.append(dict(line=l['line'],position=i,kind=kind,true_interval=target,modal_interval=interval,target_probability=float(probs[target+127]),exact=interval==target))
   for length in p['F5_prefix_lengths']:
    prefix=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(length)];out=probability_probe(m,prefix,[4,4],v,'greedy');assert out['cache_argmax_mismatches']==out['sampling_cache_mismatches']==0;probes.append(dict(prefix_length=length,**out))
   summary=[]
   for kind in ('repeat_exit','repeat_continue'):
    xs=[x for x in rows if x['kind']==kind];summary.append(dict(kind=kind,positions=len(xs),exact=sum(x['exact'] for x in xs),modal_same_pitch=sum(x['modal_interval']==0 for x in xs),mean_target_probability=sum(x['target_probability'] for x in xs)/len(xs)))
   trace=folder/f"{spec['arm']}-{spec['seed']}.json.gz";trace.write_bytes(gzip.compress(json.dumps(dict(source_rows=rows,F5_probes=probes),separators=(',',':')).encode(),mtime=0));runs.append(dict(arm=spec['arm'],seed=spec['seed'],checkpoint_sha256=spec['checkpoint_sha256'],trace_path=str(trace.relative_to(ROOT)),trace_sha256=sha(trace),source_summary=summary,F5_summary=[dict(prefix_length=x['prefix_length'],pitches=x['pitches'],same8=x['same8'],alternating8=x['alternating8'],same_direction12=x['same_direction12'],complete24=x['complete24'],stop=x['stop']) for x in probes]));print(spec['arm'],spec['seed'],summary,flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),runs=runs,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-repeat-run-v256.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
