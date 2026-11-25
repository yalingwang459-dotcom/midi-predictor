"""Final fixed-control, optimizer recovery, exposure and source gate verification."""
import json,gzip,tarfile,io,sys
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,LENGTHS
from training.quartet_span_trial import work_index,locate
from training.covered_repeat_sources import coverage_positions,replace_scheduled
r=json.loads((ROOT/'training/reports/studio-lieder-v272.json').read_text());pp=ROOT/'training/reports/studio-lieder-v272-protocol.json';p=json.loads(pp.read_text());oldp=ROOT/'training/reports/studio-lieder-v269.json';old=json.loads(oldp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(oldp)==p['control_report_sha256'];ap=ROOT/'training/research-archives/studio-lieder-v272/recoverable-v272.tar.gz';assert sha(ap)==r['archive_sha256'];assert r['new_optimizer_updates']==1024 and r['reused_control_updates']==512
with tarfile.open(ap) as t:
 for run in r['runs']:
  name=f"{run['arm']}-{run['seed']}-256.pt";raw=t.extractfile(name).read();import hashlib
  assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['updates']==256 and all(int(s['step'])==256 for s in ck['optimizer']['state'].values());assert all(k in ck for k in ('generator','new_generator','torch_rng'))
  if run['arm']=='uniform':
   prior=next(x for x in old['runs'] if x['seed']==run['seed'] and x['arm']=='expanded');assert run['checkpoint_sha256']==prior['checkpoint_sha256'];assert run['initial']==prior['initial'] and run['final']==prior['final']
  else:
   assert ck['protocol_sha256']==r['protocol_sha256'];control=next(x for x in r['runs'] if x['seed']==run['seed'] and x['arm']=='uniform');assert run['initial']==control['initial']
 for seed,digest in p['parents'].items():assert hashlib.sha256(t.extractfile(f'parent-{seed}.pt').read()).hexdigest()==digest
cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';assert sha(cp)==p['candidate_sha256'];lines=json.loads(gzip.decompress(cp.read_bytes()))
for l in lines:l.update(work=l['group'],split='train_candidate')
pos=coverage_positions(lines);assert pos==[tuple(x) for x in p['coverage_positions']];index=work_index(lines);names=sorted(index);exposures=[]
for seed in p['seeds']:
 for arm in p['arms']:
  g=torch.Generator().manual_seed(269500+seed);distinct={'repeat_exit':set(),'repeat_continue':set()};counts=Counter()
  for step in range(256):
   base=[]
   for j in range(12):
    work=names[int(torch.randint(len(names),(1,),generator=g))];entry=index[work];li,i=locate(entry,int(torch.randint(entry['ends'][-1],(1,),generator=g)));length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=g))];base.append((1,li,i,length))
   for pool,li,i,length in replace_scheduled(base,step,pos,arm=='covered_context'):
    line=lines[li];ps=[n['pitch'] for n in line['notes']]
    if i>=3 and len(set(ps[i-3:i+1]))==1 and min(i+1,length)>=4:
     kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit';counts[kind]+=1;distinct[kind].add((li,i))
  if arm=='covered_context':assert len(distinct['repeat_exit'])==16 and len(distinct['repeat_continue'])==13
  exposures.append(dict(seed=seed,arm=arm,visible_draws=dict(counts),distinct_visible={k:len(v) for k,v in distinct.items()}))
audit=json.loads((ROOT/'training/reports/studio-lieder-v272-repeat-audit.json').read_text());per_seed=[]
for seed in p['seeds']:
 a=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='uniform');b=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='covered_context');c=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='scheduled_positions');per_seed.append(dict(seed=seed,exit_wrongly_same=[a['exit_wrongly_same'],c['exit_wrongly_same'],b['exit_wrongly_same']],exit_exact=[a['exit_exact'],c['exit_exact'],b['exit_exact']],continued_exact=[a['continued_exact'],c['continued_exact'],b['continued_exact']],additional_source_gate=b['exit_wrongly_same']<min(a['exit_wrongly_same'],c['exit_wrongly_same']) and b['continued_exact']>=a['continued_exact'] and b['exit_exact']>=a['exit_exact']))
accepted=r['generic_screen_passed'] and all(x['additional_source_gate'] for x in per_seed)
out=dict(complete=True,new_updates_verified=1024,reused_control_updates_verified=512,all6endpoints_and2parents_recoverable=True,uniform_controls_byte_identical=True,initial_models_match_controls=True,source_exposure=exposures,source_audit_order=['uniform','scheduled_positions','covered_context'],source_audit=per_seed,pilot_screen_passed=accepted,music_quality_verified=False,installed=False)
(ROOT/'training/reports/studio-covered-context-v272-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
