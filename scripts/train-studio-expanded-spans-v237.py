#!/usr/bin/env python3
"""Research-only source expansion, frozen collection split and matched controls."""
import json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.repertoire_midi_trial import expand_parent_heads
from training.quartet_span_trial import admit_spans,work_index,locate
from training.midi_observation import runtime_window_notes,midi_note_history
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-expanded-spans-v237.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 oldtrain,dev,_=load_candidates(ROOT);newtrain,reserved=admit_spans(ROOT);base=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text());oldv=base['vocab'];vocab=make_vocab(oldv,oldtrain+newtrain);folder=ROOT/'training/research-archives/studio-expanded-spans-v237';folder.mkdir(exist_ok=True);parents={str(s):ROOT/f'training/research-archives/studio-relative-v203/relative-{s}-1024.pt' for s in (17,29)};gates=base['gates'];pp=ROOT/'training/reports/studio-expanded-spans-v237-protocol.json'
 protocol=dict(date='2026-11-21',seeds=[17,29],arms=['old_only','expanded'],updates_per_run=1024,batch_size=60,learning_rate=.001,parents={s:sha(p) for s,p in parents.items()},vocab=vocab,gates=gates,data_sha256=sha(ROOT/'training/research-archives/studio-spans-v236/candidates.json.gz'),source_audit_sha256=sha(ROOT/'training/reports/studio-spans-v236-verification.json'),admission_sha256=sha(ROOT/'training/reports/studio-spans-v236-admission.json'),admission='Use only admitted1312TRAINspans,12work groups,73017true targets; old8lines6049targets. All118reserved spans3eligible works5116targets and fourth designated reserved work remain excluded from model/vocab/optimization. Span cuts not phrase/end labels. CC0source library historically exposed to older models, no newly blind claim. Original unsupported events preserved; no stitched successors.',design='Matched v203relative parents and TRAIN-only expanded timing vocab shared by both arms. New class weights0,bias-8, old rows preserved. FreshAdamW0.001clip1,1024updates,60queries,rawargmax. Control12oldqueries/work across5works; expanded keeps first6same oldqueries/work plus30new queries. New work chosen uniformly among12, target uniformly among all REALpositions in that work via cumulative span lengths (not uniform over short spans), then same suffix-length distribution. Separate237000+seed source RNG leaves old draws identical. Optimizer budget matched, effective old exposure lower in expansion arm. No new model feature/loss, augmentation, source retrieval, runtime cap/ranking/repair or fabricated labels.',acceptance='BOTHexpanded seeds pass unchanged generic gates versus matched old-only final AND shared-vocab initial parent; zero direction12/constant_interval8 frozen sketches and >=0.02new-TRAINsource pitch gain versus matched control. Fixedfinal1024, no seed/checkpoint selection. Reserved model queries stay0in this pilot; any later reserved evaluation requires separately frozen protocol. Existing Grieg/sketches reused, not blind/listening acceptance. No promotion or installer from source-fit gains.',limitations='12quartet works expand TRAINcoverage but ensemble segments not solo-aesthetic gold; legacy library exposure not certified isolated. Invalid span endings are never ENDtargets. No Mac latency or music-quality approval.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 for line in oldtrain+newtrain+[dev]:prepare_line(line,vocab)
 works={}
 for i,line in enumerate(oldtrain):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[];new_index=work_index(newtrain);new_works=sorted(new_index)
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
   opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(201000+seed);ng=torch.Generator().manual_seed(237000+seed);curve=[];start=0
   for step in (256,512,768,1024):
    path=folder/f'{arm}-{seed}-{step}.pt'
    if path.exists():ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);ng.set_state(ck['new_generator']);curve=ck['curve'];start=step
   for step in range(start,1024):
    model.train();opt.zero_grad();prepared=[];batches=[]
    for work in sorted(works):
     choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(oldtrain[li]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];n=12 if arm=='old_only' else 6;ids=ids[:n];lengths=lengths[:n];prepared+=prepared_for(oldtrain,li,ids,lengths);batches.append(labels_for(oldtrain[li],ids))
    if arm=='expanded':
     for _ in range(30):
      work=new_works[int(torch.randint(len(new_works),(1,),generator=ng))];entry=new_index[work];position=int(torch.randint(entry['ends'][-1],(1,),generator=ng));li,index=locate(entry,position);length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=ng))];prepared+=prepared_for(newtrain,li,[index],[length]);batches.append(labels_for(newtrain[li],[index]))
    assert len(prepared)==60;z=query_histories(model,prepared);b={k:torch.cat([x[k] for x in batches]) for k in batches[0]};loss=onset_attack_loss(z,b)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%256==0:
     path=folder/f'{arm}-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),new_generator=ng.get_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp)),tmp);tmp.replace(path)
   model.eval();final=dict(source=source_scores(model,oldtrain),new_source=source_scores(model,newtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));run=dict(seed=seed,arm=arm,new_updates=1024,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(folder/f'{arm}-{seed}-1024.pt'));write(resultfile,run);runs.append(run);print('FINISHED',arm,seed,final['source'],final['new_source'],flush=True)
 results=[]
 for seed in (17,29):
  a=next(x for x in runs if x['seed']==seed and x['arm']=='old_only');b=next(x for x in runs if x['seed']==seed and x['arm']=='expanded');results.append(dict(seed=seed,matched=evaluate_gate(a,b,gates),parent=evaluate_gate(dict(final=b['initial']),b,gates),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']))
 archive=folder/'recoverable-v237.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed in (17,29):f.add(parents[str(seed)],arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-1024.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==1024 and all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());f.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] and x['new_source_gain']>=.02 for x in results)
 write(rp,dict(complete=True,protocol_sha256=sha(pp),new_optimizer_updates=4096,runs=runs,per_seed=results,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE prior_screen',accepted,flush=True)
if __name__=='__main__':main()
