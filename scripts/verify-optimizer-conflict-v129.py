#!/usr/bin/env python3
"""Independent gradient and all108one-step probe replays from immutable checkpoints."""
import copy,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);audit=mod('serialize129','scripts/audit-optimizer-conflict-v129.py');t=mod('setup_verify129','scripts/train-vocal-expansion-v128.py');rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes,vocals=t.setup();pf=ROOT/'training/reports/optimizer-conflict-v129-protocol.json';p=json.loads(pf.read_text());file=ROOT/'training/reports/optimizer-conflict-v129-results.json';r=json.loads(file.read_text());assert sha(pf.read_bytes())==r['protocol_sha256'] and p['source_hashes']==hashes;assert sha((ROOT/'training/reports/vocal-expansion-v128-training.json').read_bytes())==p['training_report_sha256'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};rare=[];legit=[];pool=[]
 def run(i):
  ps=[t['pitch'] for t in rows[i]['observed'] if t['pitch'] is not None];n=0
  for v in reversed(ps):
   if v!=ps[-1]:break
   n+=1
  return n
 pool=[i for i in old if run(i)>=3]
 for i in vocals:
  if run(i)>=8:(legit if rows[i]['target']['pitch']==rows[i]['observed'][-1]['pitch'] else rare).append(i)
 assert rare==p['rare_exit_indices'] and legit==p['legitimate_repeat_indices'];assert len(rare)==4 and len(legit)==2
 def logits(m,ids):
  x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=m(x,n);cl=torch.arange(255)[None,:];heads[0]=heads[0].masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);return heads,y
 def loss(m,ids,pitch=False):
  heads,y=logits(m,ids);return F.cross_entropy(heads[0],y[:,0]) if pitch else sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads))
 def grad(m,ids,pitch=False):
  params=list(m.parameters());values=torch.autograd.grad(loss(m,ids,pitch),params,allow_unused=True);return torch.cat([(g if g is not None else torch.zeros_like(param)).flatten() for param,g in zip(params,values)]).detach()
 def metrics(m,sets):
  m.eval();out={}
  with torch.no_grad():
   for name,ids in sets.items():
    total=correct=repeat=0
    for at in range(0,len(ids),128):
     heads,y=logits(m,ids[at:at+128]);z=heads[0];pred=z.argmax(-1);total+=float(F.cross_entropy(z,y[:,0],reduction='sum'));correct+=int((pred==y[:,0]).sum());repeat+=int((pred==127).sum())
    out[name]=dict(n=len(ids),pitch_nll=total/len(ids),pitch_correct=correct,predicted_repeat=repeat)
  return out
 assert len(r['results'])==len(p['models'])==4;probes=gradients=0
 for arm,parent in zip(r['results'],p['models']):
  seed,variant=arm['seed'],arm['variant'];assert (seed,variant)==(parent['seed'],parent['variant']);raw=gzip.decompress((ROOT/parent['resume_archive']).read_bytes());assert sha(raw)==parent['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==512;assert audit.state_sha(cp['model'])==arm['parent_model_state_sha256'] and audit.optimizer_sha(cp['optimizer'])==arm['parent_optimizer_state_sha256'];reference=next(full_batches(old,seed+129000,1,128))[1]+next(full_batches(horn,seed+129100,1,128))[1]+next(full_batches(new,seed+129200,1,128))[1];assert reference==p['retention_references'][str(seed)];sets=dict(rare_exit=rare,legitimate_repeat=legit,normal_train_reference=reference);m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(cp['model']);m.eval();before=metrics(m,sets);assert before==arm['before'];gr=grad(m,rare,True);assert sha(gr.numpy().tobytes())==arm['rare_gradient_sha256'];gradients+=1
  common=list(zip(full_batches(old,seed,520,32),full_batches(horn,seed+100000,520,32),full_batches(new,seed+200000,520,32),full_batches(pool,seed+300000,520,16)));supp=list(full_batches(old+horn+new if variant=='existing_source' else vocals,seed+400000,520,16));windows=p['windows'][f'{seed}:{variant}'];assert len(windows)==len(arm['windows'])==8
  def verify_probe(stored,expected_ids):
   nonlocal probes
   assert stored['indices']==expected_ids;clone=RegisterWrittenModel(len(ds),len(ws));clone.load_state_dict(cp['model']);opt=torch.optim.AdamW(clone.parameters(),lr=.001,weight_decay=.01)
   if not stored['fresh_optimizer']:opt.load_state_dict(copy.deepcopy(cp['optimizer']))
   opt.zero_grad();clone.train()
   if stored['kind']=='momentum_decay_only':
    for param in clone.parameters():param.grad=torch.zeros_like(param)
   else:loss(clone,expected_ids,stored['pitch_only']).backward()
   torch.nn.utils.clip_grad_norm_(clone.parameters(),1);opt.step();after=metrics(clone,sets);assert after==stored['after'];assert audit.state_sha(clone.state_dict())==stored['model_state_sha256'] and audit.optimizer_sha(opt.state_dict())==stored['optimizer_state_sha256'];assert after['rare_exit']['pitch_nll']-before['rare_exit']['pitch_nll']==stored['rare_pitch_nll_delta'];assert after['normal_train_reference']['pitch_nll']-before['normal_train_reference']['pitch_nll']==stored['normal_pitch_nll_delta'];probes+=1
  for window,stored in zip(windows,arm['windows']):
   step=window['step'];assert 513<=step<=520 and step==stored['step'];a,b,c,d=common[step-1];shared=a[1]+b[1]+c[1]+d[1];extra=supp[step-1][1];assert shared==window['common'] and extra==window['supplement'];gs={name:grad(m,ids) for name,ids in [('common',shared),('supplement',extra),('full',shared+extra)]};gradients+=3;assert torch.allclose(gs['full'],gs['common']*.875+gs['supplement']*.125,rtol=1e-4,atol=1e-6)
   for name,g in gs.items():
    expected=stored['gradient_comparison'][name];assert sha(g.numpy().tobytes())==expected['gradient_sha256'];assert float(torch.dot(gr.double(),g.double()))==expected['dot_rare_pitch_gradient'];assert float(F.cosine_similarity(gr.double(),g.double(),dim=0))==expected['cosine']
   assert [probe['kind'] for probe in stored['probes']]==['common','supplement','full']
   for probe,indices in zip(stored['probes'],[shared,extra,shared+extra]):verify_probe(probe,indices)
  assert [probe['kind'] for probe in arm['standalone_probes']]==['rare_pitch_saved_adam','momentum_decay_only','rare_pitch_fresh_adam']
  for probe in arm['standalone_probes']:verify_probe(probe,[] if probe['kind']=='momentum_decay_only' else rare)
  assert audit.state_sha(cp['model'])==arm['parent_model_state_sha256'] and audit.optimizer_sha(cp['optimizer'])==arm['parent_optimizer_state_sha256'];assert sha((ROOT/parent['weight_path']).read_bytes())==parent['weight_sha256'];print('VERIFIED',seed,variant,flush=True)
 assert probes==108 and gradients==100
 (ROOT/'training/reports/optimizer-conflict-v129-verification.json').write_text(json.dumps(dict(all_checks_passed=True,result_report_sha256=sha(file.read_bytes()),independent_one_step_probe_replays=probes,independent_gradient_vectors=gradients,all_parent_model_and_optimizer_states_unchanged=True,permanent_training_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
