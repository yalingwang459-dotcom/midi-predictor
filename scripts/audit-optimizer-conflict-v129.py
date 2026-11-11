#!/usr/bin/env python3
"""TRAIN-only gradients and independent one-step AdamW counterfactuals, no promotion."""
import copy,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch
from training.relative_written_attack import masked_heads
from training.source_motion_categories import observed_motion
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def state_sha(state):
 h=hashlib.sha256()
 for key in sorted(state):
  value=state[key].detach().cpu().contiguous();h.update(key.encode()+str(tuple(value.shape)).encode()+value.numpy().tobytes())
 return h.hexdigest()
def optimizer_sha(state):
 h=hashlib.sha256(json.dumps(state['param_groups'],sort_keys=True).encode())
 for k,s in sorted(state['state'].items()):h.update(str(k).encode());h.update(state_sha(s).encode())
 return h.hexdigest()
def loss_for(m,rows,ids,views,dv,wv,pitch_only=False):
 x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(m,x,n,anchors,'relative')
 return F.cross_entropy(heads[0],y[:,0]) if pitch_only else sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads))
def gradient(m,rows,ids,views,dv,wv,pitch_only=False):
 params=list(m.parameters());g=torch.autograd.grad(loss_for(m,rows,ids,views,dv,wv,pitch_only),params,allow_unused=True);return torch.cat([(torch.zeros_like(p) if v is None else v).reshape(-1) for p,v in zip(params,g)]).detach()
def metrics(m,rows,sets,views,dv,wv):
 result={};m.eval()
 with torch.no_grad():
  for name,ids in sets.items():
   total=correct=repeat=0
   for first in range(0,len(ids),128):
    selected=ids[first:first+128];x,n,y,anchors=batch(rows,selected,views,dv,wv);z=masked_heads(m,x,n,anchors,'relative')[0];pred=z.argmax(-1);total+=float(F.cross_entropy(z,y[:,0],reduction='sum'));correct+=int((pred==y[:,0]).sum());repeat+=int((pred==127).sum())
   result[name]=dict(n=len(ids),pitch_nll=total/len(ids),pitch_correct=correct,predicted_repeat=repeat)
 return result

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=mod('setup129','scripts/train-vocal-expansion-v128.py');rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes,vocals=t.setup();oldpool=[i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3];long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8];rare=[i for i in long if rows[i]['target']['pitch']!=rows[i]['observed'][-1]['pitch']];legit=[i for i in long if i not in rare];assert len(rare)==4 and len(legit)==2;trainfile=ROOT/'training/reports/vocal-expansion-v128-training.json';r=json.loads(trainfile.read_text());assert r['complete'];models=[dict(seed=a['seed'],variant=a['variant'],**{k:a['curve'][-1][k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256','schedule_sha256','common_schedule_sha256']}) for a in r['results']];references={};windows={}
 for seed in [17,29]:
  references[str(seed)]=next(full_batches(old,seed+129000,1,128))[1]+next(full_batches(horn,seed+129100,1,128))[1]+next(full_batches(new,seed+129200,1,128))[1]
  common=list(zip(full_batches(old,seed,520,32),full_batches(horn,seed+100000,520,32),full_batches(new,seed+200000,520,32),full_batches(oldpool,seed+300000,520,16)))
  for variant in ['existing_source','plus_purcell']:
   supplement=list(full_batches(old+horn+new if variant=='existing_source' else vocals,seed+400000,520,16));allsteps=[];full_digest=hashlib.sha256();common_digest=hashlib.sha256()
   for step,(a,b,c,d) in enumerate(common):
    shared=a[1]+b[1]+c[1]+d[1];extra=supplement[step][1]
    if step<512:full_digest.update(json.dumps(shared+extra,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(shared,separators=(',',':')).encode()+b'\n')
    else:allsteps.append(dict(step=step+1,common=shared,supplement=extra))
   parent=next(a for a in models if a['seed']==seed and a['variant']==variant);assert parent['schedule_sha256']==full_digest.hexdigest() and parent['common_schedule_sha256']==common_digest.hexdigest();windows[f'{seed}:{variant}']=allsteps
 protocol=dict(experiment='v129 TRAIN-only gradient and one-step optimizer conflict diagnostic',training_report_sha256=sha(trainfile.read_bytes()),models=models,source_hashes=hashes,rare_exit_indices=rare,legitimate_repeat_indices=legit,retention_references=references,windows=windows,probe_types='For each of8next scheduled windows, independent cloned common112/full-objective, supplement16/full-objective, full128/full-objective. Once per model: rare4pitch-only with saved AdamW; zero-gradient momentum+decay; rare4pitch-only with fresh AdamW. Every probe resets identical final weights and appropriate optimizer, never chains.',gradient_scope='Rare4mean pitch NLL gradient versus full CE gradients of common/supplement/full batches. Raw dot/cosine describes infinitesimal SGD only, not actual AdamW. Weighted batch identity checked at float32tol rtol1e-4 atol1e-6.',metrics='Rare4pitch NLL/correct/repeat; legitimate2; fixed balanced384TRAIN retention reference (not heldout or whole-corpus score). Actual cloned AdamW lr.001 decay.01 clip1, inherited step512 or fresh rare-step1. Fixed meaningful NLLdelta threshold1e-6, no tuned cutoff.',no_training='108independent one-step counterfactuals are diagnostic only, not new trained checkpoints or a continuation schedule. Original model and optimizer tensors must remain unchanged. No reserved/validation source, raw rollout tuning, installer or production update.',installed=False)
 pf=ROOT/'training/reports/optimizer-conflict-v129-protocol.json';assert not pf.exists() or json.loads(pf.read_text())==protocol;pf.write_text(json.dumps(protocol,indent=2)+'\n');dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};results=[]
 for info in models:
  raw=gzip.decompress((ROOT/info['resume_archive']).read_bytes());assert sha(raw)==info['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==512;weightfile=ROOT/info['weight_path'];assert sha(weightfile.read_bytes())==info['weight_sha256'];base_state=state_sha(cp['model']);base_opt=optimizer_sha(cp['optimizer']);m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(cp['model']);m.eval();sets=dict(rare_exit=rare,legitimate_repeat=legit,normal_train_reference=references[str(info['seed'])]);before=metrics(m,rows,sets,views,dv,wv);gr=gradient(m,rows,rare,views,dv,wv,True);out=[]
  def probe(kind,indices,pitch_only=False,fresh=False):
   clone=RegisterWrittenModel(len(ds),len(ws));clone.load_state_dict(cp['model']);opt=torch.optim.AdamW(clone.parameters(),lr=.001,weight_decay=.01)
   if not fresh:opt.load_state_dict(copy.deepcopy(cp['optimizer']))
   clone.train();opt.zero_grad()
   if kind=='momentum_decay_only':
    for param in clone.parameters():param.grad=torch.zeros_like(param)
   else:loss_for(clone,rows,indices,views,dv,wv,pitch_only).backward()
   torch.nn.utils.clip_grad_norm_(clone.parameters(),1);opt.step();after=metrics(clone,rows,sets,views,dv,wv);assert state_sha(cp['model'])==base_state and optimizer_sha(cp['optimizer'])==base_opt
   return dict(kind=kind,indices=indices,pitch_only=pitch_only,fresh_optimizer=fresh,after=after,rare_pitch_nll_delta=after['rare_exit']['pitch_nll']-before['rare_exit']['pitch_nll'],normal_pitch_nll_delta=after['normal_train_reference']['pitch_nll']-before['normal_train_reference']['pitch_nll'],model_state_sha256=state_sha(clone.state_dict()),optimizer_state_sha256=optimizer_sha(opt.state_dict()))
  for window in windows[f"{info['seed']}:{info['variant']}"]:
   common,supp=window['common'],window['supplement'];gc=gradient(m,rows,common,views,dv,wv);gs=gradient(m,rows,supp,views,dv,wv);gf=gradient(m,rows,common+supp,views,dv,wv);weighted=gc*.875+gs*.125;assert torch.allclose(gf,weighted,rtol=1e-4,atol=1e-6)
   comparisons={}
   for name,g in [('common',gc),('supplement',gs),('full',gf)]:
    comparisons[name]=dict(dot_rare_pitch_gradient=float(torch.dot(gr.double(),g.double())),cosine=float(F.cosine_similarity(gr.double(),g.double(),dim=0)),gradient_norm=float(g.double().norm()),gradient_sha256=sha(g.numpy().tobytes()))
   out.append(dict(step=window['step'],gradient_comparison=comparisons,weighted_identity_max_error=float((gf-weighted).abs().max()),probes=[probe('common',common),probe('supplement',supp),probe('full',common+supp)]))
  standalone=[probe('rare_pitch_saved_adam',rare,True),probe('momentum_decay_only',[],False),probe('rare_pitch_fresh_adam',rare,True,True)];results.append(dict(seed=info['seed'],variant=info['variant'],before=before,parent_model_state_sha256=base_state,parent_optimizer_state_sha256=base_opt,rare_gradient_sha256=sha(gr.numpy().tobytes()),windows=out,standalone_probes=standalone));assert sha(weightfile.read_bytes())==info['weight_sha256'];print('PROBED',info['seed'],info['variant'],flush=True)
 (ROOT/'training/reports/optimizer-conflict-v129-results.json').write_text(json.dumps(dict(protocol_sha256=sha(pf.read_bytes()),results=results,independent_one_step_probes=108,permanent_training_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
