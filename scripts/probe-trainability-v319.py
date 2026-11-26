"""TRAIN-only 96-example readout memorization diagnostic; not a music candidate."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('source',ROOT/'scripts/train-noteon-task-v317.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
sp=importlib.util.spec_from_file_location('keys',ROOT/'scripts/audit-observed-collisions-v318.py');keys=importlib.util.module_from_spec(sp);sp.loader.exec_module(keys)
import struct
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v319')
ARMS=[dict(name='ce_lr1e4',lr=1e-4,kl=0.),dict(name='ce_lr1e3',lr=1e-3,kl=0.),dict(name='ce_kl_lr1e3',lr=1e-3,kl=1.)]

def setup():
 sources,data,old,draws,obj,core=s.load();datasets={'old':old,'new':data['instrumental']};entries=[];counts={};bykey={}
 for domain,d in datasets.items():
  for index,r in enumerate(d['records']):
   if r['requested_length']!=16 or (domain=='new' and r['split']!='train_Torinesi'):continue
   history=keys.observed(sources.rows[domain][r['row']],16);key=b''.join(struct.pack('<iiff',e['inst'],e['pitch'],e['time'],e['vel']) for e in history);item=dict(domain=domain,index=index,row=r['row'],kind=r['kind'],target=int(d['targets'][index]),input_sha256=hashlib.sha256(key).hexdigest());entries.append(item);bykey.setdefault(item['input_sha256'],set()).add(item['target'])
 assert len(entries)==9315;selected=[];used_inputs=set();used_features=set()
 for domain in ('old','new'):
  for kind in ('repeat_exit','repeat_continue','background'):
   pool=[]
   for entry in entries:
    if entry['domain']!=domain or entry['kind']!=kind or len(bykey[entry['input_sha256']])!=1 or entry['input_sha256'] in used_inputs:continue
    vector=datasets[domain]['features'][entry['index']];fhash=hashlib.sha256(vector.numpy().tobytes()).hexdigest()
    if fhash in used_features:continue
    pool.append(dict(entry,feature_sha256=fhash));used_inputs.add(entry['input_sha256']);used_features.add(fhash)
    if len(pool)==16:break
   assert len(pool)==16;selected.extend(pool)
 x=torch.stack([datasets[e['domain']]['features'][e['index']] for e in selected]);y=torch.tensor([e['target'] for e in selected]);anchor_indices=[i for i,r in enumerate(old['records']) if r['requested_length']==1];anchors=[anchor_indices[(j*(len(anchor_indices)-1))//47] for j in range(48)];a=old['features'][anchors];allx=torch.cat([x,a]);assert x.shape==(96,512) and len(set(anchors))==48
 return obj,core,selected,anchors,allx,y

def objective(model,x,y,teacher,kl_weight):
 logits=model.projection('p')(x);ce=torch.nn.functional.cross_entropy(logits[:96],y);lp=logits[96:,:128].log_softmax(-1);kl=(teacher.exp()*(teacher-lp)).sum(-1).mean();return ce+kl_weight*kl

def metrics(model,x,y,teacher,selected):
 with torch.inference_mode():
  logits=model.projection('p')(x);ce=torch.nn.functional.cross_entropy(logits[:96],y);lp=logits[96:,:128].log_softmax(-1);kl=(teacher.exp()*(teacher-lp)).sum(-1).mean();pred=logits[:96,:128].argmax(-1);groups={}
  for domain in ('old','new'):
   for kind in ('repeat_exit','repeat_continue','background'):
    ids=[i for i,e in enumerate(selected) if e['domain']==domain and e['kind']==kind];groups[domain+'/'+kind]=dict(n=len(ids),correct=int((pred[ids]==y[ids]).sum()))
  return dict(correct=int((pred==y).sum()),n=96,pitch_ce=float(ce),anchor_kl=float(kl),groups=groups)

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);obj,core,selected,anchors,x,y=setup();CACHE.mkdir(exist_ok=True);prev.CACHE=CACHE;protocol=dict(date='2026-11-26',purpose='Readoutcapacity/optimizer/retentiondiagnostic,NOTcandidateorqualityimprovement',selection=selected,anchor_feature_indices=anchors,arms=ARMS,updates_per_arm=1000,batch='Same96balancedTRAINtargets+48oldTRAINone-noteanchorsinallarms,fullbatchdeterministic,originalheadinit/eval,AdamWdefaults,clip1. NoKLgradinCEarmsbutanchorforwardidentical.',selection_scope='First16eligiblepositionsperdomain/class,uniquegoldlabelrawprefixanddistinctfeaturevectors,selectedwithoutmodelpredictions;notrepresentativewholecorpus. No development or native sampling.',limits='Memorizationmayprovefitonlyon96positions;notmusicality/generalization. Moreexposuresandbalancedsubsetdifferfromv317;cannotattributeproductionfailuretoonefactor.',implementation_sha256=prev.sha(Path(__file__)),source_feature_sha256=prev.sha(ROOT/'training/reports/noteon-task-v316-features.json'),main_candidate_updates=0,planned_diagnostic_optimizer_updates=3000,installed=False)
 pp=ROOT/'training/reports/trainability-v319-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=prev.sha(pp);parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval()
 with torch.inference_mode():teacher=parent.projection('p')(x[96:])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();sv=torch.linalg.svdvals(torch.cat([x[:96],torch.ones(96,1)],dim=1).double());rank=int(torch.linalg.matrix_rank(torch.cat([x[:96],torch.ones(96,1)],dim=1).double()));results=[]
 for arm in ARMS:
  torch.set_num_threads(4);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');opt.param_groups[0]['lr']=arm['lr'];losses=[];components=[];checkpoints=[];curve=[dict(step=0,**metrics(model,x,y,teacher,selected))];start=0
  for step in (200,400,600,800,1000):
   path=CACHE/f"{arm['name']}-0-step{step:03}.json"
   if path.exists():checkpoints.append(json.loads(path.read_text()))
  if checkpoints:
   saved=prev.restore(model,opt,checkpoints[-1],ph);start=saved['step'];losses=saved['losses'];components=saved['components'];curve=[dict(step=0,**metrics(parent,x,y,teacher,selected))]+components
  for step in range(start,1000):
   opt.zero_grad(set_to_none=True);loss=objective(model,x,y,teacher,arm['kl']);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
   if (step+1)%100==0:point=dict(step=step+1,**metrics(model,x,y,teacher,selected));components.append(point);curve.append(point);print('PROBE',arm['name'],step+1,point['correct'],point['pitch_ce'],flush=True)
   if (step+1)%200==0:checkpoints.append(prev.snapshots(model,opt,arm['name'],0,step+1,losses,components,ph))
  changed=[n for n,p in model.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed and all(n.startswith('projections.1.') for n in changed);results.append(dict(arm=arm,diagnostic_updates=1000,resumed_from_step=start,losses=losses,curve=curve,checkpoints=checkpoints,changed_parameter_keys=changed,final=metrics(model,x,y,teacher,selected)))
 out=dict(complete=True,main_candidate_updates=0,actual_diagnostic_optimizer_updates=3000,development_queries=0,native_sampled_notes=0,feature_matrix=dict(affine_rank=rank,rows=96,min_singular_value=float(sv[-1]),max_singular_value=float(sv[0])),results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/trainability-v319-probe.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
