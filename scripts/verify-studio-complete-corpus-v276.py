"""Actual optimizer budgets, full sampler replay, source gates and recovery archive."""
import json,gzip,tarfile,io,sys,math,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.complete_source_sampler import CompleteSourceSampler
from training.studio_task_learning import sha

def main():
 rp=ROOT/'training/reports/studio-lieder-v276.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-lieder-v276-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];ap=ROOT/'training/research-archives/studio-lieder-v276/recoverable-v276.tar.gz';assert sha(ap)==r['archive_sha256'];old=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));extra=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));stats=[];seen=set()
 with tarfile.open(ap) as t:
  for run in r['runs']:
   arm,seed=run['arm'],run['seed'];assert (arm,seed) not in seen;seen.add((arm,seed));raw=t.extractfile(f'{arm}-{seed}-1024.pt').read();assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==r['protocol_sha256'];assert all(int(v['step'])==1024 for v in ck['optimizer']['state'].values());assert len(ck['curve'])==16
   source=old if arm=='old_vocal' else old+extra;sampler=CompleteSourceSampler(source,276500+seed);positions=sampler.draw(12288);expected=sampler.state_dict();actual=ck['source_sampler']
   for key in ('cursor','epochs','draws','size'):assert expected[key]==actual[key]
   for key in ('generator','order'):assert torch.equal(expected[key],actual[key])
   total=sum(len(l['targets']) for l in source);assert len(set(positions))==total;counts={x:0 for x in set(positions)}
   for x in positions:counts[x]+=1
   lg=torch.Generator().manual_seed(276900+seed);requested=[(16,32)[int(torch.randint(2,(1,),generator=lg))] for _ in range(12288)];assert torch.equal(lg.get_state(),ck['length_generator']);visible=0;distinct=set()
   for (li,i),length in zip(positions,requested):
    ps=[n['pitch'] for n in source[li]['notes']]
    if i>=3 and len(set(ps[i-3:i+1]))==1:assert min(i+1,length)>=4;visible+=1;distinct.add((li,i))
   assert len(distinct)==(29 if arm=='old_vocal' else 181);stats.append(dict(arm=arm,seed=seed,optimizer_steps=1024,source_draws=12288,all_source_targets_seen=total,minimum_exposures=min(counts.values()),maximum_exposures=max(counts.values()),visible_repeat_draws=visible,distinct_visible_repeat_contexts=len(distinct),first_complete_source_epoch_by_update=math.ceil(total/12)))
  for seed,digest in p['parents'].items():assert hashlib.sha256(t.extractfile(f'parent-{seed}.pt').read()).hexdigest()==digest
 assert seen=={(a,s) for a in p['arms'] for s in p['seeds']};assert r['new_optimizer_updates']==4096
 audit=json.loads((ROOT/'training/reports/studio-complete-corpus-v276-repeat-audit.json').read_text());source_gates=[]
 for seed in p['seeds']:
  a=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='old_vocal')['cohorts']['added_vocal'];b=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='expanded')['cohorts']['added_vocal'];assert a['exits']==b['exits']==85 and a['continues']==b['continues']==67;source_gates.append(dict(seed=seed,control=a,expanded=b,passed=b['exit_wrongly_same']<a['exit_wrongly_same'] and (b['continue_exact']-a['continue_exact'])/67>=-.02 and b['exit_exact']>=a['exit_exact']))
 out=dict(complete=True,actual_new_optimizer_updates_verified=4096,all4finals_and2parents_recoverable=True,actual_full_source_exposure_reconstructed=stats,additional_source_gates=source_gates,generic_screen_passed=r['generic_screen_passed'],pilot_screen_passed=r['generic_screen_passed'] and all(x['passed'] for x in source_gates),music_quality_verified=False,installed=False)
 (ROOT/'training/reports/studio-complete-corpus-v276-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
