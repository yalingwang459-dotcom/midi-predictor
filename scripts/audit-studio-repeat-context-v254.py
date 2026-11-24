"""Actual-input ambiguity and model fit on all true repeat exits/continuations."""
import json,gzip,sys,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history

def fingerprint(model,prepared,rounded=False):
 x=model.embed(prepared['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(prepared['visible']);a=x.detach().numpy()
 if rounded:a=a.round(6);a[a==0]=0.
 return hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()
def tail_run(pitches):
 n=1
 for p in reversed(pitches[:-1]):
  if p!=pitches[-1]:break
  n+=1
 return n

def group_stats(rows,key,target):
 groups=defaultdict(Counter)
 for r in rows:groups[r[key]][r[target]]+=1
 n=len(rows);return dict(positions=n,distinct_inputs=len(groups),conflicting_input_groups=sum(len(c)>1 for c in groups.values()),positions_in_conflicting_groups=sum(sum(c.values()) for c in groups.values() if len(c)>1),empirical_majority_ceiling=sum(max(c.values()) for c in groups.values())/n)
def main():
 torch.set_num_threads(1);basepath=ROOT/'training/reports/studio-horn-replay-v252.json';base=json.loads(basepath.read_text());v=json.loads((ROOT/'training/reports/studio-horn-replay-v252-protocol.json').read_text())['vocab'];horn=admit_horn(ROOT);selected=[]
 for li,l in enumerate(horn):
  ps=[n['pitch'] for n in l['notes']]
  for i in range(3,len(l['targets'])):
   if all(x==ps[i] for x in ps[i-3:i+1]):selected.append((li,i))
 assert len(selected)==62;models=[];specs=[]
 for run in base['runs']:
  path=ROOT/f"training/research-archives/studio-horn-replay-v252/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();assert len({x.detach().numpy().tobytes() for x in m.pitch.weight})==256;models.append(m);specs.append(dict(arm=run['arm'],seed=run['seed'],path=str(path.relative_to(ROOT)),sha256=sha(path)))
 pp=ROOT/'training/reports/studio-repeat-context-v254-protocol.json';p=dict(date='2026-11-24',models=specs,parent_sha256=sha(basepath),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),requested_lengths=[1,2,3,4,8,16,32,64],positions=62,design='All62previously audited true four-equal-note source contexts. Hash actual float32 embedded input AFTERcurrent duration mask and visible-duration insertion; no work/study/target in input. Also rounded6signature-only sensitivity (never round model values). Group both actual interval and repeat/change labels; retain all source continuations, no majority relabeling. Compare all four fixed models on same causal runtime suffixes. Audit whether visible equal-pitch tail-run cue adds information: compute ONLYfrom the supplied suffix, not earlier source notes. It must not split an exact input group. Not a decoder modification, run cap, recommendation to use majority labels or proof that all valid musical answers are captured.',limits='62overlapping TRAINpositions from two technical studies, unweighted empirical within-pool ceilings only; neither generalization bounds nor aesthetic gold nor literal reproduction of work-uniform/replay training mixture. No new heldout/source label invention/model selection/optimization. Related v215whole-source ambiguity and v204contour/progress features already audited; this narrower repetition-specific diagnosis is not a new cure.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 folder=ROOT/'training/research-archives/studio-repeat-context-v254';folder.mkdir(exist_ok=True);rows=[];summaries=[]
 with torch.inference_mode():
  for length in p['requested_lengths']:
   prepared=[];items=[]
   for li,i in selected:
    l=horn[li];notes,_=runtime_window_notes(l['notes'],i,length,l['meter']);q=prepare_history(midi_note_history(notes,l['meter']));prepared.append(q);target=l['targets'][i]['pitch_interval'];items.append(dict(requested_length=length,line=l['line'],position=i,actual_history_length=len(notes),target_interval=target,target_binary=int(target==0),visible_repeat_run=tail_run([n['pitch'] for n in notes]),exact_input_sha256=fingerprint(models[0],q),rounded_input_sha256=fingerprint(models[0],q,True),predictions=[]))
   cue_groups=defaultdict(set)
   for item in items:cue_groups[item['exact_input_sha256']].add(item['visible_repeat_run'])
   assert all(len(x)==1 for x in cue_groups.values()),'A suffix-only run cue cannot add information to an exact input group'
   fit=[]
   for spec,m in zip(specs,models):
    z=query_histories(m,prepared)[0];probs=z.double().softmax(-1)
    for item,head,prob in zip(items,z,probs):
     pred=int(head.argmax())-127;item['predictions'].append(dict(seed=spec['seed'],arm=spec['arm'],modal_interval=pred,probability_same=float(prob[127]),probability_true=float(prob[item['target_interval']+127])))
    fit.append(dict(seed=spec['seed'],arm=spec['arm'],exact_pitch_correct=sum(x['predictions'][-1]['modal_interval']==x['target_interval'] for x in items),binary_modal_note_correct=sum(int(x['predictions'][-1]['modal_interval']==0)==x['target_binary'] for x in items),binary_probability_majority_correct=sum(int(x['predictions'][-1]['probability_same']>=.5)==x['target_binary'] for x in items),actual_repeat_positions=34,actual_exit_positions=28))
   summaries.append(dict(requested_length=length,exact_pitch=group_stats(items,'exact_input_sha256','target_interval'),exact_binary=group_stats(items,'exact_input_sha256','target_binary'),rounded_pitch=group_stats(items,'rounded_input_sha256','target_interval'),rounded_binary=group_stats(items,'rounded_input_sha256','target_binary'),visible_run_cue_splits_exact_groups=False,model_fit=fit));rows.extend(items);print(length,summaries[-1]['exact_binary'],flush=True)
 path=folder/'all-contexts.json.gz';path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));out=dict(complete=True,protocol_sha256=sha(pp),trace_path=str(path.relative_to(ROOT)),trace_sha256=sha(path),rows=summaries,source_queries=len(selected)*len(p['requested_lengths'])*len(models),optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-repeat-context-v254.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
