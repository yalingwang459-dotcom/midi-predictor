"""True v276 optimizer/sampler continuation to fixed3072, no restart or selection."""
import json,gzip,sys,tarfile,io
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.complete_source_sampler import CompleteSourceSampler
from training.studio_task_learning import LENGTHS,sha,load_candidates,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.quartet_span_trial import work_index,locate
from training.midi_observation import midi_note_history,runtime_window_notes
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-budget-v280.json';pp=ROOT/'training/reports/studio-budget-v280-protocol.json'
 if rp.exists():
  r=json.loads(rp.read_text());assert r['complete'] and r['protocol_sha256']==sha(pp) and r['archive_sha256']==sha(ROOT/'training/research-archives/studio-budget-v280/recoverable-v280.tar.gz');print('Completed frozen trial;0new updates');return
 ancestor_path=ROOT/'training/reports/studio-lieder-v276.json';ancestor=json.loads(ancestor_path.read_text());ap=ROOT/'training/reports/studio-lieder-v276-protocol.json';base=json.loads(ap.read_text());v=base['vocab'];old,dev,_=load_candidates(ROOT);legacy=old+admit_solo(ROOT)+admit_horn(ROOT);vp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';np=ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz';vocal=json.loads(gzip.decompress(vp.read_bytes()));extra=json.loads(gzip.decompress(np.read_bytes()));new=vocal+extra
 assert sha(vp)==base['candidate_sha256'] and sha(np)==base['admitted_new_sha256']
 for i,l in enumerate(new):l.update(split='train_candidate',work=l['group'],line=f'vocal276:{i}',history=midi_note_history(l['notes'],l['meter']))
 for l in legacy+new+[dev]:prepare_line(l,v)
 folder=ROOT/'training/research-archives/studio-budget-v280';folder.mkdir(exist_ok=True);parents={}
 for run in ancestor['runs']:
  path=ROOT/f"training/research-archives/studio-lieder-v276/{run['arm']}-{run['seed']}-1024.pt"
  if not path.exists():
   original_archive=ROOT/'training/research-archives/studio-lieder-v276/recoverable-v276.tar.gz';assert sha(original_archive)==ancestor['archive_sha256']
   with tarfile.open(original_archive) as t:raw=t.extractfile(path.name).read()
   import hashlib
   assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256'];path.write_bytes(raw)
  assert sha(path)==run['checkpoint_sha256'];parents[f"{run['arm']}:{run['seed']}"]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path))
 p=dict(date='2026-11-25',ancestor_report_sha256=sha(ancestor_path),ancestor_protocol_sha256=sha(ap),parents=parents,seeds=[17,29],arms=['old_vocal','expanded'],start_update=1024,end_update=3072,new_updates_per_run=2048,actual_new_updates_planned=8192,vocab=v,gates=base['gates'],vocal_data_sha256=sha(vp),new_data_sha256=sha(np),real_roster_sha256=sha(ROOT/'training/reports/studio-real-prefixes-v279-protocol.json'),design='Continue ALL4actualv276finals including matched controls. Restore model,fullAdamWmoments/counters,oldsourceRNG,complete-source permutation/cursor/RNG,history-lengthRNG,TorchRNG. Same sources/weights/60querymixture/5headloss/lr0.001/clip1/rawargmax. No fresh optimizer or head reset, new feature/data, target replay or decoding change. Fixed3072final;512step recovery checkpoints never selected for outcome. Expanded vocal draws36864total=5.48epochs, control34.58epochs; equal updates not equal source epochs. Prior v159budget continuation improved some source fit but did not solve musicality, not a new universal cure.',acceptance='Inherited v276generic gates against matched control, own1024parent and original ancestralinitial, zero direction12/constant8,>=.02added-sourcepitchgain. Same152newrepeat-context16source gate: fewer wrongsame exits than control,continuedaccuracydrop<=.02,no exact exit loss. Additionally frozen26TRAINrealprefix roster fromv279: allcomplete24,no new-vs-referenceSame8/AB8/Direction12/constant8. BOTHseeds, fixedfinal,no gate relaxation/listening claims/installer. Reused source/dev cases not blind.',limits='Tests optimization budget in this specific recipe, not proof that more epochs suffice or architecture/dataalone cause failure. All earlier replay/attention/PCGrad/hierarchy failures retained. Existing personal-source rights/canonical alias/exact-only dedup limitations remain.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 index=work_index(legacy);names=sorted(index);cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];runs=[]
 def olddraws(g):
  out=[]
  for _ in range(60):
   work=names[int(torch.randint(len(names),(1,),generator=g))];entry=index[work];li,i=locate(entry,int(torch.randint(entry['ends'][-1],(1,),generator=g)));length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=g))];out.append((0,li,i,length))
  return out
 for seed in p['seeds']:
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   parent_spec=parents[f'{arm}:{seed}'];parent=torch.load(ROOT/parent_spec['path'],weights_only=False);assert parent['updates']==1024 and parent['protocol_sha256']==sha(ap);parent_run=next(r for r in ancestor['runs'] if r['seed']==seed and r['arm']==arm);active=vocal if arm=='old_vocal' else new;sampler=CompleteSourceSampler(active,0);g=torch.Generator();ng=torch.Generator();lg=torch.Generator();torch.manual_seed(seed);m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);opt=torch.optim.AdamW(m.parameters(),lr=.001);ck=parent
   for update in (1536,2048,2560,3072):
    path=folder/f'{arm}-{seed}-{update}.pt'
    if path.exists():ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp) and ck['parent_checkpoint_sha256']==parent_spec['sha256']
   m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);ng.set_state(ck['new_generator']);lg.set_state(ck['length_generator']);sampler.load_state_dict(ck['source_sampler']);torch.set_rng_state(ck['torch_rng']);assert all(int(s['step'])==ck['updates'] for s in opt.state.values());curve=list(ck['curve']);cache={};start=ck['updates'];print('RESTORED',seed,arm,'absoluteupdate',start,'source draws',sampler.draws,flush=True)
   # Initial forward is checked before optimization only at the genuine1024parent.
   if start==1024:
    m.eval();assert sketch_rollouts(m,cases,v)==parent_run['final']['sketches']
   for step in range(start,3072):
    draws=olddraws(g)[:48]+[(1,li,i,(16,32)[int(torch.randint(2,(1,),generator=lg))]) for li,i in sampler.draw(12)];prepared=[];labels=[]
    for pool,li,i,length in draws:
     line=(legacy,active)[pool][li];key=(pool,li,i,length)
     if key not in cache:
      ns,_=runtime_window_notes(line['notes'],i,length,line['meter']);cache[key]=prepare_history(midi_note_history(ns,line['meter']))
     prepared.append(cache[key]);labels.append(labels_for(line,[i]))
    m.train();opt.zero_grad();z=query_histories(m,prepared);batch={k:torch.cat([a[k] for a in labels]) for k in labels[0]};loss=onset_attack_loss(z,batch);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%512==0:
     path=folder/f'{arm}-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),new_generator=ng.get_state(),length_generator=lg.get_state(),source_sampler=sampler.state_dict(),torch_rng=torch.get_rng_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp),parent_checkpoint_sha256=parent_spec['sha256']),tmp);tmp.replace(path)
   m.eval();final=dict(source=source_scores(m,legacy+vocal),new_source=source_scores(m,extra),vocal_base=source_scores(m,vocal),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));path=folder/f'{arm}-{seed}-3072.pt';run=dict(seed=seed,arm=arm,new_updates=2048,cumulative_v276_updates=3072,parent_checkpoint_sha256=parent_spec['sha256'],initial=parent_run['final'],ancestral_initial=parent_run['initial'],final=final,curve=curve,checkpoint_sha256=sha(path));write(result,run);runs.append(run);print('FINISHED',seed,arm,flush=True)
 checks=[]
 for seed in p['seeds']:
  a=next(r for r in runs if r['seed']==seed and r['arm']=='old_vocal');b=next(r for r in runs if r['seed']==seed and r['arm']=='expanded');checks.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),ancestral=evaluate_gate(dict(final=b['ancestral_initial']),b,p['gates']),no_direction_or_constant=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v280.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for key,spec in parents.items():t.add(ROOT/spec['path'],arcname='parent-'+key.replace(':','-')+'.pt')
  for run in runs:
   for update in (1536,2048,2560,3072):t.add(folder/f"{run['arm']}-{run['seed']}-{update}.pt",arcname=f"{run['arm']}-{run['seed']}-{update}.pt")
 passed=all(c['matched']['pilot_effective'] and c['parent']['pilot_effective'] and c['ancestral']['pilot_effective'] and c['no_direction_or_constant'] and c['new_source_gain']>=.02 for c in checks);write(rp,dict(complete=True,protocol_sha256=sha(pp),actual_new_optimizer_updates=8192,runs=runs,per_seed=checks,generic_screen_passed=passed,additional_source_and_real_audits_required=True,pilot_screen_passed=False,archive_sha256=sha(archive),music_quality_verified=False,installed=False,promoted=False));print('COMPLETE generic',passed,flush=True)
if __name__=='__main__':main()
