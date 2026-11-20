#!/usr/bin/env python3
"""Fixed matched cold-start absolute versus interval-input trial, no output repair."""
import json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.midi_observation import runtime_window_notes,midi_note_history
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-relative-v203.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 train,dev,_=load_candidates(ROOT);old=json.loads((ROOT/'training/reports/studio-capacity-v198-protocol.json').read_text());vocab=old['vocab'];folder=ROOT/'training/research-archives/studio-relative-v203';folder.mkdir(exist_ok=True);reference_report=ROOT/'training/reports/studio-capacity-v198.json';references=json.loads(reference_report.read_text())
 protocol=dict(date='2026-11-20',seeds=[17,29],arms=['absolute','relative'],updates_per_run=1024,batch_size=60,learning_rate=.001,vocab=vocab,gates=old['gates'],reference_report_sha256=sha(reference_report),model='48GRU,256x16pitch embedding both arms, same input width and five heads',initialization='Cold-start, identical state tensors per seed across arms; no v200memorization or v201/202weights.',design='Only input pitch-token meaning differs: absolute MIDI0..127 versus signed preceding interval+127 and255for unknown initial interval. The existing timing-known flag distinguishes boundaries. Same sourceIDs/historylengths/freshAdamW/clip1/rawdecoder/fixedfinal1024. No augmentation, repeated-note constraint, reranking or generated-history target. One-note relative context deliberately has no absolute pitch token.',acceptance='Both relative seeds must pass old gates against their matched absolute final AND prior v198control48 final. No best checkpoint or seed selection. These are reused technical probes, not blind/listening/crossstyle acceptance.',installed=False,promoted=False)
 pp=ROOT/'training/reports/studio-relative-v203-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 for line in train+[dev]:prepare_line(line,vocab)
 works={}
 for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in (17,29):
  initial_state=None
  for arm in protocol['arms']:
   resultfile=folder/f'{arm}-{seed}.json'
   torch.manual_seed(seed);model=RelativeMidiModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),arm=='relative')
   if initial_state is None:initial_state={k:v.clone() for k,v in model.state_dict().items()}
   else:assert all(torch.equal(v,initial_state[k]) for k,v in model.state_dict().items())
   if resultfile.exists():runs.append(json.loads(resultfile.read_text()));continue
   opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(201000+seed);curve=[];start=0
   for step in (256,512,768,1024):
    p=folder/f'{arm}-{seed}-{step}.pt'
    if p.exists():ck=torch.load(p,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);curve=ck['curve'];start=step
   for step in range(start,1024):
    model.train();opt.zero_grad();prepared=[];batches=[]
    for work in sorted(works):
     choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];line=train[li];ids=torch.randint(len(line['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];batches.append(labels_for(line,ids))
     for index,length in zip(ids,lengths):
      key=(li,index,length)
      if key not in cache:
       notes,_=runtime_window_notes(line['notes'],index,length,line['meter']);cache[key]=prepare_history(midi_note_history(notes,line['meter']))
      prepared.append(cache[key])
    z=query_histories(model,prepared);b={k:torch.cat([x[k] for x in batches]) for k in batches[0]};loss=onset_attack_loss(z,b)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%128==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%256==0:
     p=folder/f'{arm}-{seed}-{step+1}.pt';t=p.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp),relative=arm=='relative'),t);t.replace(p)
   model.eval();final=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));run=dict(seed=seed,arm=arm,parameter_count=sum(p.numel() for p in model.parameters()),new_updates=1024,final=final,curve=curve,checkpoint_sha256=sha(folder/f'{arm}-{seed}-1024.pt'));write(resultfile,run);runs.append(run);print('FINISHED',arm,seed,final['source'],flush=True)
 gates=[]
 for seed in (17,29):
  control=next(x for x in runs if x['seed']==seed and x['arm']=='absolute');candidate=next(x for x in runs if x['seed']==seed and x['arm']=='relative');ref=next(x for x in references['results'] if x['seed']==seed and x['arm']=='control48');gates.append(dict(seed=seed,matched=evaluate_gate(control,candidate,protocol['gates']),prior=evaluate_gate(ref,candidate,protocol['gates'])))
 archive=folder/'recoverable-v203.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for run in runs:
   p=folder/f"{run['arm']}-{run['seed']}-1024.pt";ck=torch.load(p,weights_only=False);assert ck['updates']==1024 and all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());f.add(p,arcname=p.name)
 result=dict(complete=True,new_optimizer_updates=4096,protocol_sha256=sha(pp),runs=runs,per_seed=gates,archive_sha256=sha(archive),all_optimizer_steps_verified=True,pilot_screen_passed=all(g['matched']['pilot_effective'] and g['prior']['pilot_effective'] for g in gates),accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False);write(rp,result);print('COMPLETE',json.dumps(gates),flush=True)
if __name__=='__main__':main()
