"""Matched frozen-budget source expansion; raw prediction, no loop repair."""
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

def write(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-lieder-v269.json'
 if rp.exists():print('Frozen completed trial; zero new updates');return
 old,dev,_=load_candidates(ROOT);legacy=old+admit_solo(ROOT)+admit_horn(ROOT);cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';new=json.loads(gzip.decompress(cp.read_bytes()));audit=json.loads((ROOT/'training/reports/studio-expanded-v268.json').read_text());assert sha(cp)==audit['candidate_sha256'];assert not audit['missing_labels'] and not audit['exact_historical_collisions'] and not audit['cross_score_collisions'];assert audit['coverage']==dict(repeat_exit=16,repeat_continue=13)
 for i,line in enumerate(new):line.update(split='train_candidate',work=line['group'],line=f'lieder267:{line["source"]}:{line["segment"]}',history=midi_note_history(line['notes'],line['meter']))
 base=json.loads((ROOT/'training/reports/studio-solo-flute-v240-protocol.json').read_text());v=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];parents={str(s):ROOT/f'training/research-archives/studio-solo-flute-v240/expanded-{s}-1024.pt' for s in (17,29)};folder=ROOT/'training/research-archives/studio-lieder-v269';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-lieder-v269-protocol.json'
 p=dict(date='2026-11-25',seeds=[17,29],arms=['legacy_only','expanded'],updates_per_run=256,batch_size=60,learning_rate=.001,parents={k:sha(path) for k,path in parents.items()},vocab=v,gates=base['gates'],candidate_sha256=sha(cp),source_audit_sha256=sha(ROOT/'training/reports/studio-expanded-v268.json'),source_roster_sha256=sha(ROOT/'training/reports/studio-lieder-v267-protocol.json'),design='Same v240 relative GRU48 parents and shared existing v261 timing vocab, source-only five-head CE, fresh AdamW, clip1,256updates,60samples. Legacy: old5works+2solo works+ONEhorncollection, workuniform/targetuniform, suffix LENGTHS. Control60legacy; expanded first48identicallegacy+12new collectionuniform/targetuniform. Both draw all60legacy positions before arm selection; separate new RNG. No repetition oversampling/new loss/feature or output repairs. Fixed final256 both seeds, no lucky checkpoint selection. New-source20percent reduces old exposure; isolate this mixture intervention, not every reason for score changes.',admission='Finite personal-research trial ONLY of fixed41ordinary vocal spans1066targets. Composer exclusion/wholecollection split, pinned CC0project source declaration, source bodies and independent note checks, runtime parity/exact timing labels and finite monophonic16note overlap screen preserved. No globally exhaustive edition/alias/near-duplicate clearance, no commercial-weight or instrumental music-quality certification. Excluded source material never admitted.',acceptance='Both seeds pass existing generic gates against matched control and initial parent, no direction12/constant8 cases, >=.02new-source pitch accuracy gain. Source gain alone not musicality. Reused dev and12prefixes not blind. No installer or promotion.',training_admitted='research_trial_only',installed=False,promoted=False)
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
  state=torch.load(parents[str(seed)],weights_only=False)['model']
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(expand_parent_heads(state,base['vocab'],v));model.eval();initial=dict(source=source_scores(model,legacy),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,v));opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(269000+seed);ng=torch.Generator().manual_seed(269500+seed);curve=[];start=0;path=folder/f'{arm}-{seed}-256.pt'
   if path.exists():
    ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);ng.set_state(ck['new_generator']);torch.set_rng_state(ck['torch_rng']);curve=ck['curve'];start=ck['updates']
   for step in range(start,256):
    olddraws=sample(indexes[0],0,g,60);newdraws=sample(indexes[1],1,ng,12);draws=olddraws if arm=='legacy_only' else olddraws[:48]+newdraws;prepared=[];labels=[]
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
  a=next(x for x in runs if x['seed']==seed and x['arm']=='legacy_only');b=next(x for x in runs if x['seed']==seed and x['arm']=='expanded');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v269.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for seed,path in parents.items():t.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==256;assert all(int(s['step'])==256 for s in ck['optimizer']['state'].values());t.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant'] and x['new_source_gain']>=.02 for x in results);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=results,new_optimizer_updates=1024,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False));print('COMPLETE',accepted,flush=True)
if __name__=='__main__':main()
