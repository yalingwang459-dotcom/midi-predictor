"""Frozen-model source-gradient decomposition; no parameter/optimizer updates."""
import json,gzip,sys,io,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes
from training.studio_task_learning import sha

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-source-gradients-v271.json';assert not rp.exists(),'Frozen evidence'
 cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';lines=json.loads(gzip.decompress(cp.read_bytes()));base=json.loads((ROOT/'training/reports/studio-lieder-v269-protocol.json').read_text());trial=json.loads((ROOT/'training/reports/studio-lieder-v269.json').read_text());v=base['vocab'];group_sizes=defaultdict(int)
 for l in lines:group_sizes[l['group']]+=len(l['targets'])
 pools=defaultdict(list)
 for li,l in enumerate(lines):
  ps=[n['pitch'] for n in l['notes']]
  for i,t in enumerate(l['targets']):
   kind=('repeat_continue' if t['pitch_interval']==0 else 'repeat_exit') if i>=3 and len(set(ps[i-3:i+1]))==1 else 'other'
   ns,_=runtime_window_notes(l['notes'],i,16,l['meter']);pools[kind].append((prepare_history(midi_note_history(ns,l['meter'])),t,1/(len(group_sizes)*group_sizes[l['group']])))
 counts={k:len(x) for k,x in pools.items()};assert counts==dict(other=1037,repeat_exit=16,repeat_continue=13);mass={k:sum(x[2] for x in rows) for k,rows in pools.items()};assert abs(sum(mass.values())-1)<1e-12
 pp=ROOT/'training/reports/studio-source-gradients-v271-protocol.json';protocol=dict(candidate_sha256=sha(cp),parent_protocol_sha256=sha(ROOT/'training/reports/studio-lieder-v269-protocol.json'),models=[dict(arm=x['arm'],seed=x['seed'],sha256=x['checkpoint_sha256']) for x in trial['runs']],history_length=16,counts=counts,new_source_sampling_mass=mass,design='All1066 real new-source targets. Partition by source four-same-pitch exit/continue or other, even for other repeated patterns. Collectionuniform/targetuniform weights as v269 new-source branch. Fixed16-history ONLY, not actual mixture of seven training lengths, not legacy80percent or AdamW update. Compute source group-conditional mean pitchCE and full five-headCE gradients, then sampling-mass-weighted new-source-only gradient. No fit, surgery, replay or decoding changes.',interpretation='Negative cosine/directional dot is local gradient interference for this finite objective, not proof of architectural inability, causal explanation of the whole training trajectory, or warrant to repeat prior failed PCGrad. Taylor derivatives are not actual loss changes. Model weights remain unchanged.',optimizer_updates=0,installed=False)
 pp.write_text(json.dumps(protocol,indent=2)+'\n');runs=[];arrays={}
 for run in trial['runs']:
  path=ROOT/f"training/research-archives/studio-lieder-v269/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();params=list(m.named_parameters());before=[p.detach().clone() for n,p in params];ranges={};offset=0
  for n,p in params:ranges[n]=(offset,offset+p.numel());offset+=p.numel()
  sections={}
  for section,predicate in [('shared',lambda n:not n.startswith('heads.')),('pitch_head',lambda n:n.startswith('heads.0.')),('timing_role_heads',lambda n:n.startswith('heads.') and not n.startswith('heads.0.'))]:
   sections[section]=torch.tensor([j for n,(a,b) in ranges.items() if predicate(n) for j in range(a,b)])
  gmap={};losses={}
  for objective in ('pitch','full'):
   for kind,entries in pools.items():
    m.zero_grad(set_to_none=True);loss_value=0.
    for start in range(0,len(entries),64):
     batch=entries[start:start+64];z=query_histories(m,[x[0] for x in batch]);weights=torch.tensor([x[2]/mass[kind] for x in batch]);labels=torch.tensor([x[1]['pitch_interval']+127 for x in batch]);terms=F.cross_entropy(z[0],labels,reduction='none')
     if objective=='full':
      for k,vkey,field in [(2,'durations','duration_quarters'),(3,'waits','silence_quarters'),(4,'deltas','onset_delta_quarters')]:
       from fractions import Fraction as Q
       values=list(map(Q,v[vkey]));ys=torch.tensor([values.index(Q(x[1][field])) for x in batch]);terms=terms+.3*F.cross_entropy(z[k],ys,reduction='none')
      terms=terms+.3*F.cross_entropy(z[1],torch.zeros(len(batch),dtype=torch.long),reduction='none')
     loss=(terms*weights).sum();loss.backward();loss_value+=float(loss.detach())
    vector=torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).flatten() for n,p in params]).double();assert torch.isfinite(vector).all();gmap[objective,kind]=vector;losses[f'{objective}:{kind}']=loss_value;arrays[f"{run['arm']}_{run['seed']}_{objective}_{kind}"]=vector.float().numpy()
  stats=[]
  for objective in ('pitch','full'):
   for section,ids in sections.items():
    a=gmap[objective,'repeat_exit'][ids];b=gmap[objective,'repeat_continue'][ids];o=gmap[objective,'other'][ids];total=sum(mass[k]*gmap[objective,k][ids] for k in pools)
    def dot(x,y):return float(torch.dot(x,y))
    den=float(a.norm()*b.norm());stats.append(dict(objective=objective,section=section,exit_norm=float(a.norm()),continue_norm=float(b.norm()),other_norm=float(o.norm()),exit_continue_cosine=dot(a,b)/den if den else None,exit_vs_total_directional_dot=dot(a,total),exit_vs_repeat_continue_weighted_dot=mass['repeat_continue']*dot(a,b),exit_vs_other_weighted_dot=mass['other']*dot(a,o)))
  assert all(torch.equal(p.detach(),b) for (n,p),b in zip(params,before));runs.append(dict(arm=run['arm'],seed=run['seed'],checkpoint_sha256=sha(path),losses=losses,statistics=stats));print(run['arm'],run['seed'],'DONE',flush=True)
 dest=ROOT/'training/research-archives/studio-source-gradients-v271';dest.mkdir(exist_ok=True);ap=dest/'gradients.npz';np.savez_compressed(ap,**arrays);out=dict(complete=True,protocol_sha256=sha(pp),gradients_sha256=sha(ap),runs=runs,all_parameters_unchanged=True,optimizer_updates=0,installed=False,music_quality_verified=False);rp.write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
