"""Independent label/group reconstruction and all full-history probability queries."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import runtime_window_notes,midi_note_history
from training.batched_midi_queries import prepare_history

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-repeat-context-v254-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-repeat-context-v254.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];trace=ROOT/r['trace_path'];assert sha(trace)==r['trace_sha256'];rows=json.loads(gzip.decompress(trace.read_bytes()));assert len(rows)==62*8;horn=admit_horn(ROOT);lines={l['line']:l for l in horn};v=json.loads((ROOT/'training/reports/studio-horn-replay-v252-protocol.json').read_text())['vocab'];models=[];max_error=0.;queries=0
 for spec in p['models']:
  assert sha(ROOT/spec['path'])==spec['sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);m.eval();models.append(m)
 with torch.inference_mode():
  for row in rows:
   l=lines[row['line']];i=row['position'];assert len({n['pitch'] for n in l['notes'][i-3:i+1]})==1;target=l['notes'][i+1]['pitch']-l['notes'][i]['pitch'];assert row['target_interval']==target and row['target_binary']==int(target==0);notes,_=runtime_window_notes(l['notes'],i,row['requested_length'],l['meter']);h=midi_note_history(notes,l['meter']);prepared=prepare_history(h);x=models[0].embed(prepared['sequence']).clone();x[-1,31:33]=0.;x[-1,33:35]=x.new_tensor(prepared['visible']);a=x.numpy();signature=hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest();assert signature==row['exact_input_sha256'];a=a.round(6);a[a==0]=0.;assert hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()==row['rounded_input_sha256'];tail=0
   for n in reversed(notes):
    if n['pitch']!=notes[-1]['pitch']:break
    tail+=1
   assert tail==row['visible_repeat_run']
   for m,pr in zip(models,row['predictions']):
    _,z=m.cache_init(h);prob=z[0][0].double().softmax(-1);assert int(prob.argmax())-127==pr['modal_interval'];error=max(abs(float(prob[127])-pr['probability_same']),abs(float(prob[target+127])-pr['probability_true']));max_error=max(max_error,error);assert error<2e-5;queries+=1
 for summary in r['rows']:
  items=[x for x in rows if x['requested_length']==summary['requested_length']]
  for name,key,target in [('exact_pitch','exact_input_sha256','target_interval'),('exact_binary','exact_input_sha256','target_binary'),('rounded_pitch','rounded_input_sha256','target_interval'),('rounded_binary','rounded_input_sha256','target_binary')]:
   groups=defaultdict(Counter)
   for x in items:groups[x[key]][x[target]]+=1
   sm=summary[name];assert sm['distinct_inputs']==len(groups) and sm['conflicting_input_groups']==sum(len(g)>1 for g in groups.values());assert sm['positions_in_conflicting_groups']==sum(sum(g.values()) for g in groups.values() if len(g)>1);assert sm['empirical_majority_ceiling']==sum(max(g.values()) for g in groups.values())/62
  cue=defaultdict(set)
  for x in items:cue[x['exact_input_sha256']].add(x['visible_repeat_run'])
  assert all(len(c)==1 for c in cue.values())
 out=dict(complete=True,report_sha256=sha(rp),all_context_rows_verified=len(rows),full_history_probability_queries_verified=queries,maximum_batched_full_probability_error=max_error,group_majority_and_alias_counts_independently_verified=True,visible_run_does_not_split_existing_input_groups=True,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-repeat-context-v254-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
