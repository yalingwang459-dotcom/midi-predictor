#!/usr/bin/env python3
"""Frozen10/25percent source-mixture dose trial, matched parents and common draws."""
import json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.midi_observation import runtime_window_notes,midi_note_history
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-mixture-v207.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 oldtrain,dev,_=load_candidates(ROOT);newtrain,reserved=admit_repertoire(ROOT);base=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text());oldv=base['vocab'];vocab=make_vocab(oldv,oldtrain+newtrain);folder=ROOT/'training/research-archives/studio-mixture-v207';folder.mkdir(exist_ok=True);parents={str(s):ROOT/f'training/research-archives/studio-relative-v203/relative-{s}-1024.pt' for s in (17,29)};gates=base['gates'];control_path=ROOT/'training/reports/studio-repertoire-v206.json';control_report=json.loads(control_path.read_text());assert control_report['complete'];pp=ROOT/'training/reports/studio-mixture-v207-protocol.json'
 protocol=dict(control_report_sha256=sha(control_path),source_distribution_sha256=sha(ROOT/'training/reports/studio-mixture-v207-source-audit.json'),date='2026-11-20',seeds=[17,29],arms=['ratio_10','ratio_25'],updates_per_run=512,batch_size=60,learning_rate=.001,parents={s:sha(p) for s,p in parents.items()},vocab=vocab,gates=gates,data_sha256=sha(ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz'),source_audit_sha256=sha(ROOT/'training/reports/studio-repertoire-v205-verification.json'),admission='Explicitly admit only10verified whole SittTRAINcandidate lines,3998positions, to this research trial. All SittOp32one group; all Arbanreserved50lines4833positions excluded from vocabulary/optimization/model evaluation. Existing protected groups intact. Source edition BY-SA2.5 retained, research only; no commercial model clearance or aesthetic approval claimed.',design='Matched v206parents/vocab/freshAdamW/clip1/lr0.001/512updates/60queries. Reuse fixed v206old-only controls and50%results without new updates.10%uses54oldqueries and6new; old10/11perwork rotates which work has10by update.25%uses9oldqueries/work plus15new. Draw full12old and30new sourceIDs/historylengths each step, then use prefixes; both generators exactly match v20650%cohort. Only data-mixture exposure allocation differs; no augmentation, runtime rules or invented targets.',acceptance='Each ratio independently requires BOTHseeds to pass unchanged v206gates versus fixed old-only control AND shared-vocabulary initial parent, zero direction12/constant_interval8sketches and >=0.02new-source accuracy gain. Fixedfinal512; report all ratios/seeds, no best checkpoint/seed or automatic promotion. Overall pilot_screen_passed means at least one full two-seed configuration passed, not music verification. Arban remains unqueried during screening. Historical reused development, no blind/significance claim.',limitations='Historical Grieg119positions and12sketches reused; source family isolation not exhaustive beyond recorded audits. Source-fit gain is not music acceptance.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 for line in oldtrain+newtrain+[dev]:prepare_line(line,vocab)
 works={}
 for i,line in enumerate(oldtrain):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 def prepared_for(pool,li,ids,lengths):
  prepared=[]
  for index,length in zip(ids,lengths):
   key=(id(pool),li,index,length)
   if key not in cache:
    line=pool[li];notes,_=runtime_window_notes(line['notes'],index,length,line['meter']);cache[key]=prepare_history(midi_note_history(notes,line['meter']))
   prepared.append(cache[key])
  return prepared
 for seed in (17,29):
  parent=torch.load(parents[str(seed)],weights_only=False)['model'];old=RelativeMidiModel(len(oldv['durations']),len(oldv['waits']),len(oldv['deltas']),True);old.load_state_dict(parent);old.eval();oldsketch=sketch_rollouts(old,cases,oldv)
  for arm in protocol['arms']:
   resultfile=folder/f'{arm}-{seed}.json'
   if resultfile.exists():runs.append(json.loads(resultfile.read_text()));continue
   torch.manual_seed(seed);model=RelativeMidiModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),True);model.load_state_dict(expand_parent_heads(parent,oldv,vocab));model.eval();initial=dict(source=source_scores(model,oldtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));assert initial['sketches']==oldsketch
   opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(201000+seed);ng=torch.Generator().manual_seed(206000+seed);curve=[];start=0
   for step in (128,256,384,512):
    path=folder/f'{arm}-{seed}-{step}.pt'
    if path.exists():ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);ng.set_state(ck['new_generator']);curve=ck['curve'];start=step
   for step in range(start,512):
    model.train();opt.zero_grad();prepared=[];batches=[]
    for work_index,work in enumerate(sorted(works)):
     choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(oldtrain[li]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];n=(10 if work_index==step%5 else 11) if arm=='ratio_10' else 9;ids=ids[:n];lengths=lengths[:n];prepared+=prepared_for(oldtrain,li,ids,lengths);batches.append(labels_for(oldtrain[li],ids))
    if arm in ('ratio_10','ratio_25'):
     li=int(torch.randint(len(newtrain),(1,),generator=ng));ids=torch.randint(len(newtrain[li]['targets']),(30,),generator=ng).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(30,),generator=ng).tolist()];new_count=6 if arm=='ratio_10' else 15;ids=ids[:new_count];lengths=lengths[:new_count];prepared+=prepared_for(newtrain,li,ids,lengths);batches.append(labels_for(newtrain[li],ids))
    assert len(prepared)==60;z=query_histories(model,prepared);b={k:torch.cat([x[k] for x in batches]) for k in batches[0]};loss=onset_attack_loss(z,b)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%128==0:
     path=folder/f'{arm}-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),new_generator=ng.get_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp)),tmp);tmp.replace(path)
   model.eval();final=dict(source=source_scores(model,oldtrain),new_source=source_scores(model,newtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));run=dict(seed=seed,arm=arm,new_updates=512,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(folder/f'{arm}-{seed}-512.pt'));write(resultfile,run);runs.append(run);print('FINISHED',arm,seed,final['source'],final['new_source'],flush=True)
 results=[]
 for seed in (17,29):
  a=next(x for x in control_report['runs'] if x['seed']==seed and x['arm']=='old_only')
  for arm in protocol['arms']:
   b=next(x for x in runs if x['seed']==seed and x['arm']==arm);results.append(dict(seed=seed,arm=arm,matched=evaluate_gate(a,b,gates),parent=evaluate_gate(dict(final=b['initial']),b,gates),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v207.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed in (17,29):f.add(parents[str(seed)],arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-512.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==512 and all(int(s['step'])==512 for s in ck['optimizer']['state'].values());f.add(path,arcname=path.name)
 settings=[dict(arm=arm,passed=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] and x['new_source_gain']>=.02 for x in results if x['arm']==arm)) for arm in protocol['arms']];accepted=any(x['passed'] for x in settings)
 write(rp,dict(complete=True,protocol_sha256=sha(pp),new_optimizer_updates=2048,runs=runs,per_seed=results,per_setting=settings,reused_control_updates=0,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE prior_screen',accepted,flush=True)
if __name__=='__main__':main()
