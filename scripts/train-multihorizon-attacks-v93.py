#!/usr/bin/env python3
"""Matched next-only versus source-future auxiliary training; inference stays causal."""
import gzip,hashlib,importlib.util,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.relative_written_attack import representation_features
from training.multihorizon_written import MultiHorizonWrittenModel,future_targets,physical_mask,HORIZONS
ROOT=Path(__file__).resolve().parents[1]
def load_helper(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);base=load_helper('relative_pilot_v92',ROOT/'scripts/train-relative-attacks-v92.py');run=ROOT/'training/runs/multihorizon-attacks-v93';run.mkdir(exist_ok=False)
 previous=json.loads((ROOT/'training/reports/relative-attacks-v92-protocol.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==previous['data_sha256'];rows=[json.loads(s) for s in raw.splitlines()];train=[i for i,r in enumerate(rows) if r['canonical_work'] in previous['train_work_groups']];val=[i for i,r in enumerate(rows) if r['canonical_work'] in previous['validation_work_groups']];assert len(train)+len(val)==len(rows) and set(train).isdisjoint(val)
 durations,waits=previous['durations'],previous['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};views=[representation_features(r['observed'],'relative') for r in rows];future=future_targets(rows);lookup={(r['canonical_work'],r['source_line'],r['source_target_event_index']):i for i,r in enumerate(rows)};roster=[lookup[r['canonical_work'],r['source_line'],r['source_target_event_index']] for r in previous['roster']]
 protocol=dict(previous);protocol.update(variants=['next_only','multihorizon'],representation_scope='Fixed relative/full observed history from v92',auxiliary_horizons=list(HORIZONS),auxiliary_weight_per_horizon=.2,loss='v92 next-attack loss plus .2 masked CE for each horizon2/4/8',future_target_scope='Signed future pitch displacement from current OBSERVED anchor, linked only within the same source work and line. Labels only; not inference inputs or source retrieval.',auxiliary_valid_train={str(h):sum(future[i][1][j] for i in train) for j,h in enumerate(HORIZONS)},auxiliary_valid_validation={str(h):sum(future[i][1][j] for i in val) for j,h in enumerate(HORIZONS)},capacity_control='Both variants have identical auxiliary-head parameters; next-only leaves those heads unused. Inference returns next-attack heads only.')
 (ROOT/'training/reports/multihorizon-attacks-v93-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.time()
 for seed in protocol['seeds']:
  torch.manual_seed(seed);initial=MultiHorizonWrittenModel(len(durations),len(waits)).state_dict()
  for variant in protocol['variants']:
   m=MultiHorizonWrittenModel(len(durations),len(waits));m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=protocol['learning_rate']);rng=random.Random(seed);steps=0;logs=[]
   for epoch in range(protocol['epochs']):
    order=list(train);rng.shuffle(order);m.train();total=aux_total=0.
    for at in range(0,len(order),protocol['batch']):
     ids=order[at:at+protocol['batch']];x,n,y,anchors=base.batch(rows,ids,views,dv,wv,'relative');aux_loss=torch.tensor(0.)
     if variant=='multihorizon':z,aux=m.forward_with_future(x,n)
     else:z=m(x,n);aux=[]
     z[0]=physical_mask(z[0],anchors);loss=sum((1 if j==0 else .3)*F.cross_entropy(a,y[:,j]) for j,a in enumerate(z))
     for j,a in enumerate(aux):
      valid=torch.tensor([future[i][1][j] for i in ids]);target=torch.tensor([future[i][0][j] for i in ids])
      if valid.any():aux_loss=aux_loss+.2*F.cross_entropy(physical_mask(a,anchors)[valid],target[valid])
     loss=loss+aux_loss;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();steps+=1;total+=float(loss.detach())*len(ids);aux_total+=float(aux_loss.detach())*len(ids)
    logs.append(dict(epoch=epoch+1,loss=total/len(train),auxiliary_loss=aux_total/len(train)));print(seed,variant,epoch+1,logs[-1],flush=True)
   metrics=base.evaluate(m,rows,val,views,dv,wv,'relative');training=base.evaluate(m,rows,train,views,dv,wv,'relative');cases=[dict(roster_index=k,**base.rollout(m,rows[i]['observed'],durations,waits,'relative')) for k,i in enumerate(roster)];auxmetrics={}
   m.eval()
   with torch.no_grad():
    for j,h in enumerate(HORIZONS):
     correct=count=0
     for at in range(0,len(val),protocol['batch']):
      ids=val[at:at+protocol['batch']];x,n,y,anchors=base.batch(rows,ids,views,dv,wv,'relative');_,a=m.forward_with_future(x,n);valid=torch.tensor([future[i][1][j] for i in ids]);target=torch.tensor([future[i][0][j] for i in ids]);correct+=int((physical_mask(a[j],anchors).argmax(-1)[valid]==target[valid]).sum());count+=int(valid.sum())
     auxmetrics[str(h)]=dict(n=count,accuracy=correct/count)
   file=ROOT/f'training/weights/research/multihorizon-attacks-v93-{variant}-seed{seed}.safetensors';save_file(m.state_dict(),str(file));torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),protocol=protocol),run/f'{variant}-seed{seed}-resume.pt')
   results.append(dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in m.parameters()),updates=steps,epochs=logs,train=training,validation=metrics,auxiliary_validation=auxmetrics,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rollout_same24=sum(c['same24'] for c in cases),rollout_unknown_stops=sum(c['stopped'] is not None for c in cases),rollouts=cases));print('FINAL',seed,variant,metrics,flush=True)
 report=dict(status='SOURCE_FUTURE_AUXILIARY_ABLATION_NOT_MUSIC_APPROVAL',protocol=protocol,results=results,seconds=time.time()-start,optimizer_updates=sum(r['updates'] for r in results),research_training_performed=True,production_corpus_admitted=False,music_quality_verified=False,installed=False)
 (ROOT/'training/reports/multihorizon-attacks-v93-training.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',[(r['seed'],r['variant'],r['validation']['pitch_accuracy'],r['rollout_same24']) for r in results],flush=True)
if __name__=='__main__':main()
