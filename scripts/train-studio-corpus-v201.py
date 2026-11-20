#!/usr/bin/env python3
"""Fixed-budget corpus-fit trial, both seeds, raw runtime decoder and old gates."""
import json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.midi_observation import runtime_window_notes,midi_note_history
from training.capacity_studio_model import CapacityStudioModel
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-corpus-v201.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 train,dev,data=load_candidates(ROOT);old=json.loads((ROOT/'training/reports/studio-capacity-v198-protocol.json').read_text());vocab=old['vocab'];folder=ROOT/'training/research-archives/studio-corpus-v201';folder.mkdir(exist_ok=True)
 parents={str(s):ROOT/f'training/research-archives/studio-capacity-v198/control48-{s}-64.pt' for s in (17,29)}
 protocol=dict(date='2026-11-20',seeds=[17,29],updates_per_seed=1024,batch_size=60,learning_rate=.001,optimizer='fresh AdamW; clip1',history_lengths=LENGTHS,vocab=vocab,parents={s:sha(p) for s,p in parents.items()},gates=old['gates'],train_positions=6049,train_works=5,dev_positions=119,design='Five works balanced12queries/work/update; source line then position sampled uniformly; genuine runtime suffix length drawn uniformly. Fixed final1024, no early/best seed selection. Both seeds must pass unchanged gates against their own unchanged parent. Batch outputs and gradients tested against independent runtime calls. This jointly changes training budget/rate/history mix, not an isolated causal test of any one hyperparameter. No fake generated targets, repeats constraints or decoder edits.',limitations='Historically reused Grieg development and v195sketches, not blind or cross-style acceptance. No new corpus collected. The16sample v200 memorization weights are not parents.',promoted=False,installed=False)
 pp=ROOT/'training/reports/studio-corpus-v201-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==json.loads(json.dumps(protocol))
 else:write(pp,protocol)
 for line in train+[dev]:prepare_line(line,vocab)
 works={}
 for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in (17,29):
  resultfile=folder/f'seed-{seed}.json'
  if resultfile.exists():runs.append(json.loads(resultfile.read_text()));continue
  torch.manual_seed(seed);model=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),48);model.load_state_dict(torch.load(parents[str(seed)],weights_only=False)['model'])
  initial=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(201000+seed);curve=[];start=0
  for step in (256,512,768,1024):
   p=folder/f'seed-{seed}-{step}.pt'
   if p.exists():ck=torch.load(p,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);curve=ck['curve'];start=step
  for step in range(start,1024):
   model.train();opt.zero_grad();prepared=[];batches=[]
   for work in sorted(works):
    choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];line=train[li];ids=torch.randint(len(line['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[i] for i in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];batches.append(labels_for(line,ids))
    for index,length in zip(ids,lengths):
     key=(li,index,length)
     if key not in cache:
      notes,_=runtime_window_notes(line['notes'],index,length,line['meter']);cache[key]=prepare_history(midi_note_history(notes,line['meter']))
     prepared.append(cache[key])
   z=query_histories(model,prepared);batch={k:torch.cat([b[k] for b in batches]) for k in batches[0]};loss=onset_attack_loss(z,batch)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
   loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   if (step+1)%128==0:
    curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(seed,curve[-1],flush=True)
   if (step+1)%256==0:
    path=folder/f'seed-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp)),tmp);tmp.replace(path)
  model.eval();final=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));run=dict(seed=seed,new_updates=1024,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(folder/f'seed-{seed}-1024.pt'));run['gate']=evaluate_gate(dict(final=initial),run,protocol['gates']);write(resultfile,run);runs.append(run);print('GATE',seed,json.dumps(run['gate']),flush=True)
 archive=folder/'recoverable-v201.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed in (17,29):
   p=folder/f'seed-{seed}-1024.pt';ck=torch.load(p,weights_only=False);assert ck['updates']==1024 and all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());f.add(p,arcname=p.name);f.add(parents[str(seed)],arcname=f'parent-{seed}.pt')
 result=dict(complete=True,new_optimizer_updates=2048,protocol_sha256=sha(pp),runs=runs,archive_sha256=sha(archive),all_optimizer_steps_verified=True,pilot_screen_passed=all(r['gate']['pilot_effective'] for r in runs),accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False);write(rp,result);print('COMPLETE technical_screen',result['pilot_screen_passed'],flush=True)
if __name__=='__main__':main()
