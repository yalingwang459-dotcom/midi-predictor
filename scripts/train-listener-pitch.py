#!/usr/bin/env python3
"""Fixed v43 listener target test; no runtime decoder changes or checkpoint selection."""
import copy,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn import functional as F
from training.train import load_data
from training.temporal_note_model import features,dataset
from training.capacity_note_model import CapacityNoteModel
from training.listening_review import preference_pairs
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('merge-fresh-note-models.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def paths(manifest,rows,labels,phase):
 cases=[c for c in manifest['cases'] if c['phase']==phase]
 pairs=preference_pairs(labels,[c['id'] for c in cases],schema='midi-listening-v43',letters='AB')['pairs']
 result=[]
 for pair in pairs:
  c=next(c for c in cases if c['id']==pair['case']);r=rows[c['source_split']][c['source_row']];timing=r['observed_timing'][-32:]
  assert r['composition_id']==c['composition']
  tensors=[]
  for letter in (pair['preferred'],pair['rejected']):
   events=next(a['events'] for a in c['candidates'] if a['letter']==letter);xx=[];yy=[]
   for i in range(8,32):
    xx.append(features(events[:i],timing[:i],64));yy.append(events[i][2]-events[i-1][2]+127)
   tensors.append((torch.tensor(xx),torch.tensor(yy)))
  result.append((pair,tensors))
 return result

def margins(m,pairs):
 # Caller controls grad context. Dropout is disabled for trajectory scores.
 was=m.training;m.eval();out=[]
 for _,paths_ in pairs:
  scores=[F.log_softmax(m(x)[0],-1).gather(1,y[:,None]).sum() for x,y in paths_]
  out.append(scores[0]-scores[1])
 m.train(was)
 return torch.stack(out)

def main():
 torch.set_num_threads(1);study=ROOT/'training/runs/pitch-preference-v43';lock=json.loads((study/'labels-locked.json').read_text());summary=json.loads((study/'collection-summary.json').read_text());assert summary['eligible_for_predeclared_small_test']
 for phase,name in [('fit','fit-labels.json'),('gate','locked-gate-labels.json')]:assert json.loads((study/name).read_text())==lock[phase]
 manifest=json.loads((study/'private-manifest.json').read_text());_,rows,dh=load_data(ROOT/'training/data/source-integrity-personal-v29');assert dh==manifest['data_hash']
 cp=ROOT/'training/runs/capacity-note-personal-v39/seed-42/width160.pt';assert hashlib.sha256(cp.read_bytes()).hexdigest()==manifest['checkpoint_sha256'];state=torch.load(cp,weights_only=True)
 ref=CapacityNoteModel(160);ref.load_state_dict(state['model'],strict=True);ref.eval()
 for p in ref.parameters():p.requires_grad_(False)
 fit=paths(manifest,rows,lock['fit'],'fit')
 excluded=set(manifest['excluded_v40_compositions'])|{c['composition'] for c in manifest['cases'] if c['phase']=='gate'}
 replay=[r for r in rows['train'] if r['composition_id'] not in excluded];data=dataset(replay,64);pools=h.style_pools(replay)
 with torch.no_grad():base=margins(ref,fit).detach()
 out=ROOT/'training/runs/listener-pitch-v44';out.mkdir(exist_ok=False);results=[]
 validation=dataset(rows['validation'],64)
 old=json.loads((ROOT/'training/reports/listening-validation-v40-key.json').read_text())
 prompts=[]
 for c in old['cases']:
  prompts.append((c['id'],rows['train'][c['train_row']]))
 for seed in (42,43,44):
  for arm,weight in [('control',0.),('preference',.2)]:
   torch.manual_seed(seed);m=copy.deepcopy(ref)
   for p in m.parameters():p.requires_grad_(True)
   opt=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=.01);rng=torch.Generator().manual_seed(seed+144000);logs=[]
   for step in range(100):
    m.train();ids=h.style_batch(pools,32,rng);x,y=data[0][ids],data[1][ids];z=m(x)
    ce=F.cross_entropy(z[0],y[:,0])+.25*sum(F.cross_entropy(a,y[:,j]) for j,a in enumerate(z[1:],1))
    with torch.no_grad():q=F.softmax(ref(x)[0],-1)
    kl=F.kl_div(F.log_softmax(z[0],-1),q,reduction='batchmean');margin=margins(m,fit);pref=F.softplus(-(margin-base)/24).mean();loss=ce+.5*kl+weight*pref
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%25==0:
     entry=dict(step=step+1,source_loss=float(ce.detach()),kl=float(kl.detach()),preference_loss=float(pref.detach()));logs.append(entry);print(json.dumps(dict(seed=seed,arm=arm,**entry)),flush=True)
   torch.save(dict(model=m.state_dict(),width=160,seed=seed,updates=100,data_hash=dh,arm=arm,initial_sha256=manifest['checkpoint_sha256']),out/f'{seed}-{arm}.pt')
   # Gate is first constructed after fitting; it never enters optimizer/selection.
   gate=paths(manifest,rows,lock['gate'],'gate')
   with torch.no_grad():fit_margin=margins(m,fit).tolist();gate_margin=margins(m,gate).tolist()
   result=dict(seed=seed,arm=arm,fit_margin=fit_margin,gate_margin=gate_margin,validation=h.evaluate(m,validation,rows['validation']),raw_v40=[dict(case=i,result=audit.raw_rollout(m,r)) for i,r in prompts],logs=logs)
   results.append(result);(out/'partial-evaluation.json').write_text(json.dumps(results,indent=2)+'\n')
 with torch.no_grad():reference=dict(fit_margin=base.tolist(),gate_margin=margins(ref,gate).tolist(),validation=h.evaluate(ref,validation,rows['validation']))
 report=dict(protocol='ARTICULATION-AND-PITCH-PREFERENCES-V42-V43.md; fixed100updates; all3paired seeds; final only; no runtime correction',optimizer_updates=600,fit_pairs=[p for p,_ in fit],gate_pairs=[p for p,_ in gate],reference=reference,results=results,replay_rows=len(replay),excluded_compositions=sorted(excluded),labels_sha256=hashlib.sha256((study/'labels-locked.json').read_bytes()).hexdigest(),installed_in_desktop=False,music_quality_verified=False)
 (ROOT/'training/reports/listener-pitch-v44-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
