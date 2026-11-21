#!/usr/bin/env python3
"""Matched true-source direction probability-mass loss; unchanged raw pitch argmax."""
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
from training.direction_mass_loss import direction_mass_loss

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-direction-mass-v232.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 oldtrain,dev,_=load_candidates(ROOT);newtrain,reserved=admit_repertoire(ROOT);base=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text());oldv=base['vocab'];vocab=make_vocab(oldv,oldtrain+newtrain);folder=ROOT/'training/research-archives/studio-direction-mass-v232';folder.mkdir(exist_ok=True);parents={str(s):ROOT/f'training/research-archives/studio-relative-v203/relative-{s}-1024.pt' for s in (17,29)};gates=base['gates'];control_path=ROOT/'training/reports/studio-repertoire-v206.json';control_report=json.loads(control_path.read_text());assert control_report['complete'];pp=ROOT/'training/reports/studio-direction-mass-v232-protocol.json'
 protocol=dict(control_report_sha256=sha(control_path),direction_audit_sha256=sha(ROOT/'training/reports/studio-direction-v208-audit.json'),group_mass_weight=.2,date='2026-11-21',seeds=[17,29],arms=['group_mass'],updates_per_run=512,batch_size=60,learning_rate=.001,parents={s:sha(p) for s,p in parents.items()},vocab=vocab,gates=gates,data_sha256=sha(ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz'),source_audit_sha256=sha(ROOT/'training/reports/studio-repertoire-v205-verification.json'),admission='Optimize only old6049position pool. Same expanded vocabulary as v206old-only control, built from already designated TRAIN pools. Sitt3998positions scored for transfer, not optimized in this pair; not blind. Arban4833positions excluded from all model queries and training. Existing protected groups intact. Source licenses and prior lineage limits retained; no commercial or aesthetic approval claimed.',design='Reuse v206old_only controls, same v203relative parents/vocab/uniformsourceIDs/historylengths/AdamW0.001/clip1/512updates/60queries. Add0.2negative log total pitch probability in the true-source negative/zero/positive interval group to unchanged five-head CE. All three groups treated symmetrically; legitimate repeated source notes remain zero-group targets. No margin, auxiliary head, source replay, group-first decoder, runtime correction, hard turn or invented generated-history labels. This is related to failed v209ranking and historical motion audits, not a new guaranteed cure. Tests distinguish group probability mass from a maximum rival logit.',acceptance='BOTHseeds must pass unchanged generic failure/retention/minimum-benefit gates against v206old-only controls AND shared-vocabulary initial parent, plus zero direction12/constant_interval8sketches. Fixedfinal512; group-mass coefficient0.2frozen, no checkpoint/seed selection. Sitt accuracy is diagnostic, no source-expansion-gain criterion because Sitt not optimized. Arban remains unopened during screening. Reused development, no blind/listening claim.',limitations='Historical Grieg119positions and12sketches reused; source family isolation not exhaustive beyond recorded audits. Source-fit gain is not music acceptance.',installed=False,promoted=False)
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
    for work in sorted(works):
     choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(oldtrain[li]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];n=12;ids=ids[:n];lengths=lengths[:n];prepared+=prepared_for(oldtrain,li,ids,lengths);batches.append(labels_for(oldtrain[li],ids))
    if arm=='expanded':
     li=int(torch.randint(len(newtrain),(1,),generator=ng));ids=torch.randint(len(newtrain[li]['targets']),(30,),generator=ng).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(30,),generator=ng).tolist()];prepared+=prepared_for(newtrain,li,ids,lengths);batches.append(labels_for(newtrain[li],ids))
    assert len(prepared)==60;z=query_histories(model,prepared);b={k:torch.cat([x[k] for x in batches]) for k in batches[0]};base_loss=onset_attack_loss(z,b);mass_loss=direction_mass_loss(z[0],b['labels'][:,0],b['label_mask'][:,0]);loss=base_loss+protocol['group_mass_weight']*mass_loss
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),base_loss=float(base_loss.detach()),direction_mass_loss=float(mass_loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%128==0:
     path=folder/f'{arm}-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),new_generator=ng.get_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp)),tmp);tmp.replace(path)
   model.eval();final=dict(source=source_scores(model,oldtrain),new_source=source_scores(model,newtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));run=dict(seed=seed,arm=arm,new_updates=512,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(folder/f'{arm}-{seed}-512.pt'));write(resultfile,run);runs.append(run);print('FINISHED',arm,seed,final['source'],final['new_source'],flush=True)
 results=[]
 for seed in (17,29):
  a=next(x for x in control_report['runs'] if x['seed']==seed and x['arm']=='old_only');b=next(x for x in runs if x['seed']==seed and x['arm']=='group_mass');results.append(dict(seed=seed,matched=evaluate_gate(a,b,gates),parent=evaluate_gate(dict(final=b['initial']),b,gates),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v232.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed in (17,29):f.add(parents[str(seed)],arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-512.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==512 and all(int(s['step'])==512 for s in ck['optimizer']['state'].values());f.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] for x in results)
 write(rp,dict(complete=True,protocol_sha256=sha(pp),new_optimizer_updates=1024,runs=runs,per_seed=results,reused_control_updates=0,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE prior_screen',accepted,flush=True)
if __name__=='__main__':main()
