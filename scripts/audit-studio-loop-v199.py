#!/usr/bin/env python3
"""Read-only teacher/free context diagnosis; never creates invented targets."""
import copy,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,prepare_line,short_query,sha,flags
from training.midi_observation import midi_note_history
from training.capacity_studio_model import CapacityStudioModel

def metrics(logits,targets):
 truth=torch.tensor(targets);pred=logits.argmax(-1);prob=logits.softmax(-1)
 return dict(positions=len(targets),accuracy=float((pred==truth).float().mean()),cross_entropy=float(torch.nn.functional.cross_entropy(logits,truth)),truth_interval_counts=dict(Counter(str(i-127) for i in targets)),predicted_interval_counts=dict(Counter(str(i-127) for i in pred.tolist())),mean_entropy=float((-(prob*prob.clamp_min(1e-30).log()).sum(-1)).mean()))

def main():
 torch.set_num_threads(1);train,dev,_=load_candidates(ROOT);vocab=json.loads((ROOT/'training/reports/studio-capacity-v198-protocol.json').read_text())['vocab'];report=dict(version=199,new_optimizer_updates=0,installed=False,scope='Read-only causal context audit. Development has been reused historically, not blind. Oracle timing is a diagnostic ablation unavailable in ordinary generation. A free-history error is compared to the recorded source continuation, not a unique correct composition. No generated histories receive training labels.',models=[])
 starts=list(range(3,len(dev['targets'])-24,8));report['source_prefix_indices']=starts
 for line in train+[dev]:prepare_line(line,vocab)
 for arm,hidden in [('control48',48),('grown128',128)]:
  for seed in (17,29):
   path=ROOT/f'training/research-archives/studio-capacity-v198/{arm}-{seed}-64.pt';state=torch.load(path,weights_only=False);model=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),hidden);model.load_state_dict(state['model']);model.eval();result=dict(arm=arm,seed=seed,checkpoint_sha256=sha(path),teacher={},oracle_timing_rollouts=[])
   with torch.no_grad():
    for split,lines in [('train',train),('development',[dev])]:
     # Evaluate all real source positions, exactly four observed notes maximum.
     zz=[];tt=[];repeated=[];alternating=[]
     for line in lines:
      ids=list(range(len(line['targets'])));z=short_query(model,line,ids,[4]*len(ids))[0];offset=len(tt);zz.append(z);tt.extend(line['batch']['labels'][:,0].tolist());p=[n['pitch'] for n in line['notes']]
      for i in ids:
       if i>=2 and p[i]==p[i-1]==p[i-2]:repeated.append(offset+i)
       if i>=3 and p[i]==p[i-2] and p[i-1]==p[i-3] and p[i]!=p[i-1]:alternating.append(offset+i)
     z=torch.cat(zz);result['teacher'][split]=metrics(z,tt)
     for name,ids in [('after_three_same',repeated),('after_ABAB',alternating)]:
      result['teacher'][split][name]=metrics(z[ids],[tt[i] for i in ids]) if ids else dict(positions=0)
    for start in starts:
     notes=copy.deepcopy(dev['notes'][max(0,start-3):start+1]);predicted=[];trace=[];stop=None
     for step in range(24):
      idx=start+step;_,z=model.cache_init(midi_note_history(notes,dev['meter']));logits=z[0][0];interval=int(logits.argmax())-127;pitch=notes[-1]['pitch']+interval
      # Paired counterfactual: restore actual source pitches but keep same oracle timing.
      real=copy.deepcopy(dev['notes'][max(0,start-3):idx+1]);_,teacher=model.cache_init(midi_note_history(real,dev['meter']));actual=dev['notes'][idx+1]['pitch'];teacher_pitch=real[-1]['pitch']+int(teacher[0][0].argmax())-127
      top=torch.topk(logits.softmax(-1),3);trace.append(dict(source_index=idx,actual_next_pitch=actual,predicted_pitch=pitch,teacher_predicted_pitch=teacher_pitch,top_intervals=[dict(interval=int(k)-127,probability=float(v)) for k,v in zip(top.indices,top.values)]))
      if not 0<=pitch<=127:stop='invalid_pitch';break
      n=copy.deepcopy(dev['notes'][idx+1]);n['pitch']=pitch;notes.append(n);predicted.append(pitch)
     result['oracle_timing_rollouts'].append(dict(source_prefix_end=start,pitches=predicted,complete24=len(predicted)==24,stop=stop,**flags(predicted),trace=trace))
   report['models'].append(result);print(arm,seed,'train',result['teacher']['train']['accuracy'],'dev',result['teacher']['development']['accuracy'],'oracle_AB8',sum(x['alternating8'] for x in result['oracle_timing_rollouts']),flush=True)
 out=ROOT/'training/reports/studio-loop-v199-audit.json';out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
