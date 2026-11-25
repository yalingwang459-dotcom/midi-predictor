"""Covered natural repetition sources, target-matched context ablation, raw prediction."""
import json,gzip,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.quartet_span_trial import work_index,locate
from training.repertoire_midi_trial import expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate
from training.covered_repeat_sources import coverage_positions,replace_scheduled
from collections import Counter

def write(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-lieder-v272.json'
 if rp.exists():print('Frozen completed trial; zero new updates');return
 old,dev,_=load_candidates(ROOT);legacy=old+admit_solo(ROOT)+admit_horn(ROOT);cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';new=json.loads(gzip.decompress(cp.read_bytes()));audit=json.loads((ROOT/'training/reports/studio-expanded-v268.json').read_text());assert sha(cp)==audit['candidate_sha256'];assert not audit['missing_labels'] and not audit['exact_historical_collisions'] and not audit['cross_score_collisions'];assert audit['coverage']==dict(repeat_exit=16,repeat_continue=13)
 for i,line in enumerate(new):line.update(split='train_candidate',work=line['group'],line=f'lieder267:{line["source"]}:{line["segment"]}',history=midi_note_history(line['notes'],line['meter']))
 base=json.loads((ROOT/'training/reports/studio-solo-flute-v240-protocol.json').read_text());v=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];parents={str(s):ROOT/f'training/research-archives/studio-solo-flute-v240/expanded-{s}-1024.pt' for s in (17,29)};folder=ROOT/'training/research-archives/studio-lieder-v272';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-lieder-v272-protocol.json'
 control_report=ROOT/'training/reports/studio-lieder-v269.json';controls=json.loads(control_report.read_text());positions=coverage_positions(new);assert len(positions)==29
 p=dict(date='2026-11-25',seeds=[17,29],arms=['scheduled_positions','covered_context'],updates_per_run=256,batch_size=60,learning_rate=.001,parents={k:sha(path) for k,path in parents.items()},vocab=v,gates=base['gates'],candidate_sha256=sha(cp),source_audit_sha256=sha(ROOT/'training/reports/studio-expanded-v268.json'),control_report_sha256=sha(control_report),controls=[dict(seed=x['seed'],checkpoint_sha256=x['checkpoint_sha256']) for x in controls['runs'] if x['arm']=='expanded'],coverage_positions=positions,design='Same v240 parents/shared v261vocab/AdamW0.001/clip1/source5headCE/raw argmax and RNG draws as v269 expanded. Reuse its two exact 256update uniform controls, do not retrain for luck. Two new arms each256updates. Both keep48legacy+first10new uniform queries, replace final2new slots by fixed hash-ordered cycle of all29 real four-samepitch contexts. scheduled_positions retains overwritten slot requestedLENGTHS; covered_context uses16 for those SAMEsource targets, preserving first10andold histories. This pair isolates scheduled-context intervention given identical position exposure. Versus uniform, schedule changes target distribution as well as coverage. No note/target modification, inferred END, output rule or ranking loss.',admission='Same finite personal-research41vocalspan1066target pilot as v269. Source/license/canonical-alias/dedup limitations retained; not instrumental gold or commercial weight clearance. Real repeats13 and exits16 all preserved.',acceptance='Both covered seeds pass unchanged generic gates against uniform control and scheduled_positions final and own parent, no direction12/constant8 cases, >=.02new-source pitch gain vsuniform. Additional source29context16history audit: fewer wrongly_same exits than both controls, no loss of correct continuations vsuniform, no loss of exact exit accuracy vsuniform. Fixedfinal256, no seed/checkpoint choice or gate relaxation. Reused12sketches/Grieg dev not blind; no automatic installer or musicality claim.',limits='Previous replay/count/contrast/PCGrad trials failed. This is a bounded exposure/context hypothesis test, not a promised cure or architectural cause proof. Uniform control has512previous updates; new arms1024newupdates. Old/new query budget60unchanged.',training_admitted='research_trial_only',installed=False,promoted=False)

 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in legacy+new+[dev]:prepare_line(line,v)
 indexes=[work_index(legacy),work_index(new)];cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 def sample(index,pool,g,n):
  names=sorted(index);out=[]
  for _ in range(n):
   work=names[int(torch.randint(len(names),(1,),generator=g))];entry=index[work];li,i=locate(entry,int(torch.randint(entry['ends'][-1],(1,),generator=g)));length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=g))];out.append((pool,li,i,length))
  return out
 for seed in p['seeds']:
  control=next(x for x in controls['runs'] if x['seed']==seed and x['arm']=='expanded');runs.append(dict(**{k:v for k,v in control.items() if k not in ('arm','new_updates')},arm='uniform',new_updates=0,reused_updates=256,reused_checkpoint=f'training/research-archives/studio-lieder-v269/expanded-{seed}-256.pt'))
  state=torch.load(parents[str(seed)],weights_only=False)['model']
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(expand_parent_heads(state,base['vocab'],v));model.eval();initial=dict(source=source_scores(model,legacy),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,v));opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(269000+seed);ng=torch.Generator().manual_seed(269500+seed);curve=[];start=0;path=folder/f'{arm}-{seed}-256.pt'
   if path.exists():
    ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);ng.set_state(ck['new_generator']);torch.set_rng_state(ck['torch_rng']);curve=ck['curve'];start=ck['updates']
   for step in range(start,256):
    olddraws=sample(indexes[0],0,g,60);newdraws=sample(indexes[1],1,ng,12);newdraws=replace_scheduled(newdraws,step,positions,arm=='covered_context');draws=olddraws[:48]+newdraws;prepared=[];labels=[]
    for pool,li,i,length in draws:
     line=(legacy,new)[pool][li];key=(pool,li,i,length)
     if key not in cache:
      ns,_=runtime_window_notes(line['notes'],i,length,line['meter']);cache[key]=prepare_history(midi_note_history(ns,line['meter']))
     prepared.append(cache[key]);labels.append(labels_for(line,[i]))
    model.train();opt.zero_grad();z=query_histories(model,prepared);batch={k:torch.cat([a[k] for a in labels]) for k in labels[0]};loss=onset_attack_loss(z,batch);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%64==0:
     curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),new_generator=ng.get_state(),torch_rng=torch.get_rng_state(),curve=curve,updates=step+1,protocol_sha256=sha(pp)),tmp);tmp.replace(path);print(arm,seed,curve[-1],flush=True)
   model.eval();final=dict(source=source_scores(model,legacy),new_source=source_scores(model,new),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,v));run=dict(seed=seed,arm=arm,new_updates=256,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(path));write(result,run);runs.append(run);print('FINISHED',seed,arm,flush=True)
 results=[]
 for seed in p['seeds']:
  a=next(x for x in runs if x['seed']==seed and x['arm']=='uniform');b=next(x for x in runs if x['seed']==seed and x['arm']=='covered_context');c=next(x for x in runs if x['seed']==seed and x['arm']=='scheduled_positions');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),context_matched=evaluate_gate(c,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v272.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for seed,path in parents.items():t.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=ROOT/run['reused_checkpoint'] if run['arm']=='uniform' else folder/f"{run['arm']}-{run['seed']}-256.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==256;assert all(int(s['step'])==256 for s in ck['optimizer']['state'].values());t.add(path,arcname=f"{run['arm']}-{run['seed']}-256.pt")
 accepted=all(x['matched']['pilot_effective'] and x['context_matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant'] and x['new_source_gain']>=.02 for x in results);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=results,new_optimizer_updates=1024,reused_control_updates=512,archive_sha256=sha(archive),generic_screen_passed=accepted,additional_source_audit_required=True,pilot_screen_passed=False,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False));print('COMPLETE generic',accepted,flush=True)
if __name__=='__main__':main()
