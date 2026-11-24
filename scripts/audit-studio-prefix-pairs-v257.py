"""Natural matched source histories: identical last four inputs, different past."""
import json,gzip,sys,hashlib,statistics
from pathlib import Path
from collections import defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.repeat_run_midi_model import RepeatRunMidiModel
from training.midi_observation import runtime_window_notes,midi_note_history
from training.batched_midi_queries import prepare_history

def digest(x,rounded=False):
 a=x.detach().numpy().copy()
 if rounded:a=a.round(6);a[a==0]=0.
 return hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()
def matrix(m,h):
 q=prepare_history(h);x=m.embed(q['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(q['visible']);return x

def main():
 torch.set_num_threads(1);base=ROOT/'training/reports/studio-repeat-run-v255.json';r=json.loads(base.read_text());v=json.loads((ROOT/'training/reports/studio-repeat-run-v255-protocol.json').read_text())['vocab'];models=[];specs=[]
 for run in r['runs']:
  path=ROOT/f"training/research-archives/studio-repeat-run-v255/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RepeatRunMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),run['arm']=='run_cue');m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models.append(m);specs.append(dict(arm=run['arm'],seed=run['seed'],path=str(path.relative_to(ROOT)),sha256=sha(path)))
 horn=admit_horn(ROOT);contexts=[];groups=defaultdict(list);reference=models[next(i for i,x in enumerate(specs) if x['arm']=='run_cue' and x['seed']==17)]
 with torch.inference_mode():
  for li,l in enumerate(horn):
   for i in range(15,len(l['targets'])):
    if len({n['pitch'] for n in l['notes'][i-3:i+1]})!=1:continue
    notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);h=midi_note_history(notes,l['meter']);x=matrix(reference,h);row=dict(index=len(contexts),line=l['line'],source_line_index=li,source_position=i,study=l['study_number'],target_interval=l['targets'][i]['pitch_interval'],target_binary=int(l['targets'][i]['pitch_interval']==0),input_sha256=digest(x),rounded_input_sha256=digest(x,True),tail4_input_sha256=digest(x[-4:]),notes=notes,meter=l['meter']);contexts.append(row);groups[(row['study'],row['tail4_input_sha256'])].append(row['index'])
  pairs=[];excluded=[]
  for key,ids in groups.items():
   exits=[i for i in ids if not contexts[i]['target_binary']];continues=[i for i in ids if contexts[i]['target_binary']]
   for e in exits:
    for c in continues:
     a,b=contexts[e],contexts[c]
     if a['input_sha256']==b['input_sha256'] or a['rounded_input_sha256']==b['rounded_input_sha256']:excluded.append([e,c]);continue
     pairs.append(dict(index=len(pairs),exit_context=e,continue_context=c,study=key[0]))
  assert pairs;pp=ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json';p=dict(date='2026-11-24',models=specs,baseline_sha256=sha(base),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),history_length=16,common_tail_length=4,contexts=contexts,pairs=pairs,excluded_identical_or_rounded_identical_inputs=excluded,design='All natural within-same-study opposite source outcomes after four equal pitches, with identical actual final4embedded inputs INCLUDINGcausalrun cue, same16observed-history length, but different earlier12inputs. Pair construction uses source/inputs only, no model response selection. Preserve each real prefix and its actual target; do not splice events, transpose notes, invent successor labels or call other musically possible answers wrong. For each frozen model verify common tail equality; unroll earlier12then4common inputs and compare native full-history probabilities and classes. Measure signed source-repeat probability contrast P0(continue)-P0(exit), source-specific label likelihood preference and prefix hidden-state distance aftereachcommon tail event. No training or alternative decoder.',limits='Correlated source pairs from historically TRAIN-exposed technical studies, not independent trials or listener judgments. Identical last4executed inputs makes differences here effects of earlier inputs, but does not prove sole loop cause, semantic musical memory or architecture-wide inability. Hidden-distance contraction is descriptive, not itself an error; small probability contrasts can still change modes. Run cue is held equal by pair construction, so it cannot explain tail input differences. Finite source fidelity is not unique aesthetic correctness.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
  if pp.exists():assert json.loads(pp.read_text())==p
  else:pp.write_text(json.dumps(p,indent=2)+'\n')
  folder=ROOT/'training/research-archives/studio-prefix-pairs-v257';folder.mkdir(exist_ok=True);runs=[]
  for spec,m in zip(specs,models):
   states=[];inputs=[];probs=[];rows=[];maximum_native_probability_error=0.
   for ctx in contexts:
    h=midi_note_history(ctx['notes'],ctx['meter']);x=matrix(m,h);inputs.append(x);_,state=m.rnn(x[:-4][None]);chain=[state[-1,0].clone()]
    for event in x[-4:]:
     _,state=m.rnn(event[None,None],state);chain.append(state[-1,0].clone())
    states.append(chain);z=[head(state[-1]) for head in m.heads];prob=z[0][0].double().softmax(-1);_,native=m.cache_init(h);pn=native[0][0].double().softmax(-1);assert [int(a[0].argmax()) for a in z]==[int(a[0].argmax()) for a in native];error=float((prob-pn).abs().max());maximum_native_probability_error=max(maximum_native_probability_error,error);assert error<2e-5;probs.append(prob)
   for pair in pairs:
    e,c=pair['exit_context'],pair['continue_context'];assert torch.equal(inputs[e][-4:],inputs[c][-4:]);assert not torch.equal(inputs[e][:-4],inputs[c][:-4]);a,b=probs[e],probs[c];target=contexts[e]['target_interval']+127;delta=float(b[127]-a[127]);distances=[float((x-y).norm()) for x,y in zip(states[e],states[c])];rows.append(dict(pair=pair['index'],exit_context=e,continue_context=c,p_repeat_exit=float(a[127]),p_repeat_continue=float(b[127]),source_repeat_probability_contrast=delta,source_pair_log_preference=float(a[target].clamp_min(1e-300).log()+b[127].clamp_min(1e-300).log()-b[target].clamp_min(1e-300).log()-a[127].clamp_min(1e-300).log()),modal_exit=int(a.argmax())-127,modal_continue=int(b.argmax())-127,both_source_binary_modes_correct=int(a.argmax())!=127 and int(b.argmax())==127,hidden_distances=distances,hidden_distance_retention_after4=distances[-1]/distances[0] if distances[0] else None))
   path=folder/f"{spec['arm']}-{spec['seed']}.json.gz";path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));summary=dict(pair_count=len(rows),positive_source_repeat_contrasts=sum(x['source_repeat_probability_contrast']>1e-6 for x in rows),near_zero_contrasts=sum(abs(x['source_repeat_probability_contrast'])<=1e-6 for x in rows),negative_contrasts=sum(x['source_repeat_probability_contrast'] < -1e-6 for x in rows),median_source_repeat_probability_contrast=statistics.median(x['source_repeat_probability_contrast'] for x in rows),both_source_binary_modes_correct=sum(x['both_source_binary_modes_correct'] for x in rows),positive_source_pair_log_preference=sum(x['source_pair_log_preference']>1e-6 for x in rows),median_hidden_distance_retention_after4=statistics.median(x['hidden_distance_retention_after4'] for x in rows if x['hidden_distance_retention_after4'] is not None),maximum_native_probability_error=maximum_native_probability_error);runs.append(dict(**spec,trace_path=str(path.relative_to(ROOT)),trace_sha256=sha(path),summary=summary));print(spec['arm'],spec['seed'],summary,flush=True)
  out=dict(complete=True,protocol_sha256=sha(pp),contexts=len(contexts),pairs=len(pairs),runs=runs,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-prefix-pairs-v257.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
