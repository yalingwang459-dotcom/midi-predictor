#!/usr/bin/env python3
"""Exact executed-input grouping and same-context source fit, no label repairs."""
import hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes

def signature(model,prepared):
 x=model.embed(prepared['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(prepared['visible']);return hashlib.sha256(str(tuple(x.shape)).encode()+x.numpy().tobytes()).hexdigest()

def stats(groups):
 n=sum(sum(c.values()) for c in groups.values());conflicts=[sum(c.values()) for c in groups.values() if len(c)>1];ceiling=sum(max(c.values()) for c in groups.values())/n;entropy=-sum(count/n*math.log(count/sum(c.values())) for c in groups.values() for count in c.values())
 return dict(positions=n,distinct_inputs=len(groups),conflicting_groups=len(conflicts),positions_in_conflicting_groups=sum(conflicts),empirical_majority_fit_ceiling=ceiling,empirical_conditional_entropy_nats=entropy)

def main():
 torch.set_num_threads(1);old,_,_=load_candidates(ROOT);v=json.loads((ROOT/'training/reports/studio-repertoire-v206-protocol.json').read_text())['vocab'];specs=[];models=[]
 for seed in (17,29):
  path=ROOT/f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt';model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();assert len({row.numpy().tobytes() for row in model.pitch.weight.detach()})==256;models.append(model);specs.append(dict(seed=seed,path=str(path.relative_to(ROOT)),sha256=sha(path)))
 pp=ROOT/'training/reports/studio-input-alias-v215-protocol.json';p=dict(date='2026-11-20',models=specs,requested_lengths=[1,2,3,4,8,16,32],positions=6049,data_sha256=sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),design='All old TRAIN positions at each genuine runtime suffix length. Hash actual float32 embedded model-input matrices after current duration mask/visible metadata insertion, including shape. Compare relative versus absolute token modes using same injective embedding table; source/work IDs and labels are excluded from signatures. Relative model accuracy measured on these exact same observations for BOTH fixed sparse seeds. All source continuations preserved, no majority relabeling or group sampling.',limits='Empirical within-pool majority/entropy are descriptive memorization bounds on these records, not population generalization or unique acceptable music. Transposition-invariant collisions and several valid continuations are natural, not automatically annotation errors. Absolute token grouping is diagnostic only, not an alternate trained decoder. No dev/reserved model queries or optimization.')
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 reports=[];witnesses=[]
 with torch.inference_mode():
  for length in p['requested_lengths']:
   groups={False:defaultdict(Counter),True:defaultdict(Counter)};rows=[];targets=[];members=defaultdict(list)
   for line in old:
    for i,t in enumerate(line['targets']):
     notes,_=runtime_window_notes(line['notes'],i,length,line['meter']);prepared=prepare_history(midi_note_history(notes,line['meter']));rows.append(prepared);target=t['pitch_interval'];targets.append(target+127)
     for relative in (False,True):
      models[0].relative=relative;key=signature(models[0],prepared);groups[relative][key][target]+=1
      if relative:members[key].append(dict(line=line['line'],source_index=i,actual_history=len(notes),observed_last_pitches=[n['pitch'] for n in notes[-4:]],target_interval=target))
   models[0].relative=True;fits=[]
   for seed,model in zip((17,29),models):
    correct=0;loss_sum=0.
    for start in range(0,len(rows),128):
     z=query_histories(model,rows[start:start+128])[0];truth=torch.tensor(targets[start:start+128]);correct+=int((z.argmax(-1)==truth).sum());loss_sum+=float(torch.nn.functional.cross_entropy(z,truth,reduction='sum'))
    fits.append(dict(seed=seed,pitch_accuracy=correct/len(rows),pitch_CE=loss_sum/len(rows)))
   reports.append(dict(requested_history=length,relative_input=stats(groups[True]),absolute_input=stats(groups[False]),actual_relative_model_fit=fits));conflicts=[(key,c) for key,c in groups[True].items() if len(c)>1];conflicts.sort(key=lambda x:(-sum(x[1].values()),x[0]));witnesses.append(dict(requested_history=length,largest_conflicting_groups=[dict(input_sha256=key,target_counts=dict(c),member_count=len(members[key]),first_source_witnesses=members[key][:8]) for key,c in conflicts[:12]]));print(length,'relative ceiling',reports[-1]['relative_input']['empirical_majority_fit_ceiling'],'fit',[x['pitch_accuracy'] for x in fits],flush=True)
 out=dict(protocol_sha256=sha(pp),rows=reports,witnesses=witnesses,new_optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False,scope=p['limits']);(ROOT/'training/reports/studio-input-alias-v215.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
