"""All milestone optimizer and full sampler history, frozen source/real gates."""
import json,gzip,tarfile,io,sys,hashlib,math
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.complete_source_sampler import CompleteSourceSampler

def main():
 r=json.loads((ROOT/'training/reports/studio-budget-v280.json').read_text());pp=ROOT/'training/reports/studio-budget-v280-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];folder=ROOT/'training/research-archives/studio-budget-v280';archive=folder/'recoverable-v280.tar.gz';assert sha(archive)==r['archive_sha256'];vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));extra=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));exposure=[];milestones=[]
 with tarfile.open(archive) as t:
  for run in r['runs']:
   arm,seed=run['arm'],run['seed'];ps=p['parents'][f'{arm}:{seed}'];raw=t.extractfile(f'parent-{arm}-{seed}.pt').read();assert hashlib.sha256(raw).hexdigest()==ps['sha256'];parent=torch.load(io.BytesIO(raw),weights_only=False);assert parent['updates']==1024
   lines=vocal if arm=='old_vocal' else vocal+extra;sampler=CompleteSourceSampler(lines,276500+seed);lg=torch.Generator().manual_seed(276900+seed);counts=Counter()
   for update in (1024,1536,2048,2560,3072):
    needed=12*update-sampler.draws
    for pos in sampler.draw(needed):counts[pos]+=1
    for _ in range(needed):torch.randint(2,(1,),generator=lg)
    if update==1024:ck=parent
    else:
     raw=t.extractfile(f'{arm}-{seed}-{update}.pt').read();ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['protocol_sha256']==r['protocol_sha256'] and ck['parent_checkpoint_sha256']==ps['sha256'];assert all(int(s['step'])==update for s in ck['optimizer']['state'].values());milestones.append(dict(arm=arm,seed=seed,absolute_update=update,optimizer_counters_verified=True))
     if update==3072:assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256']
    expected=sampler.state_dict();actual=ck['source_sampler'];assert ck['updates']==update
    for key in ('cursor','epochs','draws','size'):assert expected[key]==actual[key]
    for key in ('generator','order'):assert torch.equal(expected[key],actual[key])
    assert torch.equal(lg.get_state(),ck['length_generator'])
   assert len(counts)==sum(len(l['targets']) for l in lines);exposure.append(dict(arm=arm,seed=seed,total_vocal_draws=sampler.draws,distinct_targets=len(counts),minimum_exposures=min(counts.values()),maximum_exposures=max(counts.values()),cumulative_vocal_epochs=sampler.draws/len(counts)))
 assert r['actual_new_optimizer_updates']==8192 and len(milestones)==16
 boundarypath=ROOT/'training/reports/studio-budget-boundary-v280-verification.json';boundary=json.loads(boundarypath.read_text());assert boundary['complete'] and boundary['protocol_sha256']==r['protocol_sha256'];assert all(x['model_and_optimizer_bit_exact'] for x in boundary['results'])
 audit=json.loads((ROOT/'training/reports/studio-budget-v280-repeat-audit.json').read_text());sourcegates=[]
 for seed in p['seeds']:
  a=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='old_vocal')['cohorts']['added_vocal'];b=next(x for x in audit['runs'] if x['seed']==seed and x['arm']=='expanded')['cohorts']['added_vocal'];assert a['exits']==b['exits']==85 and a['continues']==b['continues']==67;sourcegates.append(dict(seed=seed,control=a,expanded=b,passed=b['exit_wrongly_same']<a['exit_wrongly_same'] and b['exit_exact']>=a['exit_exact'] and (b['continue_exact']-a['continue_exact'])/67>=-.02))
 realpath=ROOT/'training/reports/studio-budget-real-v280.json';real=json.loads(realpath.read_text());realpp=ROOT/'training/reports/studio-budget-real-v280-protocol.json';realp=json.loads(realpp.read_text());original=ROOT/'training/reports/studio-real-prefixes-v279-protocol.json';assert sha(original)==p['real_roster_sha256'] and realp['roster']==json.loads(original.read_text())['roster'];realgates=[]
 for seed in p['seeds']:
  s=next(x for x in real['runs'] if x['seed']==seed and x['arm']=='expanded');realgates.append(dict(seed=seed,complete24=s['complete24'],new_vs_reference_counts=s['new_vs_reference_counts'],passed=s['complete24']==26 and not any(s['new_vs_reference_counts'].values())))
 passed=r['generic_screen_passed'] and all(x['passed'] for x in sourcegates+realgates)
 out=dict(complete=True,actual_new_optimizer_updates_verified=8192,verification_only_optimizer_replays=1024,all16continued_checkpoints_and4parents_recoverable=True,milestones=milestones,exposure=exposure,boundary_verification_sha256=sha(boundarypath),source_gates=sourcegates,real_prefix_gates=realgates,pilot_screen_passed=passed,music_quality_verified=False,installed=False)
 (ROOT/'training/reports/studio-budget-v280-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
