"""Frozen-feature diagnostic classifiers only; never steer native generation."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys,random
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,groups):
 pred=p>=.5;pos=y==1;neg=~pos;tp=int((pred&pos).sum());tn=int((~pred&neg).sum());auc=float(((p[pos,None]>p[neg][None,:]).float()+.5*(p[pos,None]==p[neg][None,:]).float()).mean());return dict(count=len(y),exit_recall=tp/int(pos.sum()),continue_recall=tn/int(neg.sum()),balanced_accuracy=.5*(tp/int(pos.sum())+tn/int(neg.sum())),accuracy=float((pred==y.bool()).float().mean()),auc=auc,brier=float(((p-y)**2).mean()),per_group=[dict(group=g,count=sum(v==g for v in groups),correct=sum(bool(pred[i]==y[i]) for i,v in enumerate(groups) if v==g)) for g in sorted(set(groups))])
def fit(x,y,train,val,seed,permuted=False):
 torch.manual_seed(seed);mean=x[train].mean(0);std=x[train].std(0).clamp_min(.001);z=(x-mean)/std;target=y.clone()
 if permuted:target[train]=target[train][torch.randperm(len(train))]
 net=torch.nn.Linear(x.shape[1],1);opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01);losses=[];t=target[train];weights=torch.where(t==1,len(t)/(2*int((t==1).sum())),len(t)/(2*int((t==0).sum())))
 for _ in range(256):
  opt.zero_grad(set_to_none=True);logits=net(z[train]).flatten();loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,t,reduction='none')*weights).mean();loss.backward();opt.step();losses.append(float(loss.detach()))
 with torch.inference_mode():p=net(z).flatten().sigmoid()
 return dict(weight=net.weight.detach().tolist(),bias=net.bias.detach().tolist(),losses=losses,probabilities=p.tolist())
def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');rp=ROOT/'training/reports/notochord-v289-source-baseline.json';baseline=json.loads(rp.read_text());fp=cache/'v289-source-features.safetensors';assert sha(fp)==baseline['features_sha256'];f=load_file(str(fp));raw=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz').read_bytes()));ids=[i for i,r in enumerate(raw) if r['kind']!='background'];rows=[raw[i] for i in ids];assert len(rows)==411;train=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train']);val=torch.tensor([i for i,r in enumerate(rows) if r['split']=='validation']);assert len(train)==286 and len(val)==125;y=torch.tensor([float(r['kind']=='repeat_exit') for r in rows]);groups=[r['group'] for r in rows]
 protocol=dict(row_ids=ids,train_row_ids=[ids[i] for i in train],validation_row_ids=[ids[i] for i in val],source_baseline_sha256=sha(rp),seeds=[17,29],arms=['past_only','gold_time_velocity_conditional','run_length_only','past_only_shuffled_training_labels'],updates_per_arm_seed=256,loss='Train-label class-balanced BCE',optimizer='AdamW lr0.01 weight_decay0.01 default others, full batch, fixed final256',normalization='Train-only mean/std floor0.001',scope='Diagnostic linear classifiers only. No generation routing or model-weight change. Gold-conditioned arm has future source timing/velocity and is not deployable. Validation is reused development vocal data; unknown pretraining exposure. Fixed thresholds0.5, no tuning/seed selection.')
 (ROOT/'training/reports/notochord-v290-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;features=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for row in rows:
   m.reset()
   for e in row['events'][:row['target_event_index']]:m.feed(**e)
   features.append(m.h_proj(m.h).tanh().flatten().clone())
 past=torch.stack(features);cond=f['features'][ids];run=torch.tensor([[float(r['preceding_same_run'])] for r in rows]);feature_path=cache/'v290-past-only-features.safetensors';save_file(dict(features=past,row_ids=torch.tensor(ids)),str(feature_path));results=[]
 for seed in (17,29):
  for arm,x,shuffle in [('past_only',past,False),('gold_time_velocity_conditional',cond,False),('run_length_only',run,False),('past_only_shuffled_training_labels',past,True)]:
   a=fit(x,y,train,val,seed,shuffle);b=fit(x,y,train,val,seed,shuffle);assert a==b,'Deterministic full optimizer replay mismatch';p=torch.tensor(a['probabilities']);results.append(dict(seed=seed,arm=arm,train=metrics(y[train],p[train],[groups[i] for i in train]),validation=metrics(y[val],p[val],[groups[i] for i in val]),classifier=a));print(seed,arm,results[-1]['validation']['balanced_accuracy'],flush=True)
 majority=float(y[train].mean()>=.5);base=torch.full_like(y,majority);out=dict(complete=True,diagnostic_classifier_optimizer_updates=2048,verification_only_replayed_updates=2048,notochord_optimizer_updates=0,past_feature_sha256=sha(feature_path),validation_majority_classifier=metrics(y[val],base[val],[groups[i] for i in val]),results=results,scope=protocol['scope'],installed=False,music_quality_verified=False)
 (ROOT/'training/reports/notochord-v290-probe.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
