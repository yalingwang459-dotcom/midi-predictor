"""Rebuild gradient statistics and exact v269 new-source sampling exposure."""
import json,gzip,hashlib,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.quartet_span_trial import work_index,locate
from training.studio_task_learning import LENGTHS
rp=ROOT/'training/reports/studio-source-gradients-v271.json';r=json.loads(rp.read_text());p=json.loads((ROOT/'training/reports/studio-source-gradients-v271-protocol.json').read_text());ap=ROOT/'training/research-archives/studio-source-gradients-v271/gradients.npz';assert hashlib.sha256(ap.read_bytes()).hexdigest()==r['gradients_sha256'];data=np.load(ap,allow_pickle=False);v=json.load(open(ROOT/'training/reports/studio-lieder-v269-protocol.json'))['vocab'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);ids=[];offset=0
for name,param in m.named_parameters():
 if not name.startswith('heads.'):ids.extend(range(offset,offset+param.numel()))
 offset+=param.numel()
for run in r['runs']:
 prefix=f"{run['arm']}_{run['seed']}_"
 for objective in ('pitch','full'):
  a=data[prefix+objective+'_repeat_exit'].astype('float64')[ids];b=data[prefix+objective+'_repeat_continue'].astype('float64')[ids];o=data[prefix+objective+'_other'].astype('float64')[ids];total=p['new_source_sampling_mass']['repeat_exit']*a+p['new_source_sampling_mass']['repeat_continue']*b+p['new_source_sampling_mass']['other']*o;stat=next(x for x in run['statistics'] if x['objective']==objective and x['section']=='shared');assert np.isclose(np.dot(a,total),stat['exit_vs_total_directional_dot'],atol=2e-6,rtol=2e-6);assert np.isclose(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),stat['exit_continue_cosine'],atol=2e-6)
cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';lines=json.loads(gzip.decompress(cp.read_bytes()));eligible={}
for li,l in enumerate(lines):
 l.update(work=l['group'],split='train_candidate');ps=[n['pitch'] for n in l['notes']]
 for i,t in enumerate(l['targets']):
  if i>=3 and len(set(ps[i-3:i+1]))==1:eligible[li,i]='repeat_continue' if t['pitch_interval']==0 else 'repeat_exit'
index=work_index(lines);names=sorted(index);exposures=[]
for seed in (17,29):
 g=torch.Generator().manual_seed(269500+seed);counts=Counter();visible=Counter();distinct={k:set() for k in ('repeat_exit','repeat_continue')};dist_visible={k:set() for k in distinct}
 for step in range(256):
  for j in range(12):
   work=names[int(torch.randint(len(names),(1,),generator=g))];entry=index[work];li,i=locate(entry,int(torch.randint(entry['ends'][-1],(1,),generator=g)));length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=g))];kind=eligible.get((li,i),'other');counts[kind]+=1
   if kind!='other':
    distinct[kind].add((li,i))
    if min(i+1,length)>=4:visible[kind]+=1;dist_visible[kind].add((li,i))
 assert sum(counts.values())==3072;exposures.append(dict(seed=seed,sampled_positions=dict(counts),sampled_with_four_repeats_visible=dict(visible),distinct_sampled={k:len(x) for k,x in distinct.items()},distinct_with_four_repeats_visible={k:len(x) for k,x in dist_visible.items()}))
assert r['all_parameters_unchanged'] and r['optimizer_updates']==0
out=dict(complete=True,gradient_vectors_verified=24,shared_gradient_statistics_recomputed=True,actual_fixed_seed_new_source_exposures=exposures,source_exit_positions=16,source_continue_positions=13,optimizer_updates=0,scope='Sampling reconstructed exactly from v269 independent new RNG; not legacy branch, no optimization. Shared gradient diagnostics use only16-history new data, not actual AdamW mixture updates.')
(ROOT/'training/reports/studio-source-gradients-v271-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
