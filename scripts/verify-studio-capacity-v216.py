"""Restore archived states and independently reproduce fixed capacity trial scores."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,prepare_line,source_scores,dev_scores,sketch_rollouts,LENGTHS
from training.wider_relative_midi_model import WiderRelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-capacity-v216';pp=ROOT/'training/reports/studio-capacity-v216-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-capacity-v216.json').read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(folder/'recoverable-v216.tar.gz')==r['archive_sha256'];train,dev,_=load_candidates(ROOT);v=p['vocab']
 for line in train+[dev]:prepare_line(line,v)
 groups={}
 for i,line in enumerate(train):groups.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[]
 with tarfile.open(folder/'recoverable-v216.tar.gz') as f:
  for seed in p['seeds']:
   assert hashlib.sha256(f.extractfile(f'parent-{seed}.pt').read()).hexdigest()==p['parents'][str(seed)]
   g=torch.Generator().manual_seed(201000+seed)
   for step in range(1024):
    for work in sorted(groups):
     ids=groups[work];li=ids[int(torch.randint(len(ids),(1,),generator=g))];torch.randint(len(train[li]['targets']),(12,),generator=g);torch.randint(len(LENGTHS),(12,),generator=g)
   for arm in p['arms']:
    run=next(x for x in r['runs'] if x['seed']==seed and x['arm']==arm);data=f.extractfile(f'{arm}-{seed}-1024.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());assert torch.equal(g.get_state(),ck['generator']);assert run['changed_requested']==run['changed_actual']==0
    m=WiderRelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),p['hidden'][arm]);m.load_state_dict(ck['model']);m.eval();assert source_scores(m,train)==run['final']['source'];assert dev_scores(m,dev)==run['final']['development'];assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert sum(x.numel() for x in m.parameters())==run['parameters'];verified.append(dict(seed=seed,arm=arm,updates=1024,sampled_queries=61440,actual_scores_and_rollouts_reproduced=True))
   small=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='small');large=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='large');result=next(x for x in r['per_seed'] if x['seed']==seed);assert evaluate_gate(small,large,p['gates'])==result['matched'];assert evaluate_gate(dict(final=large['initial']),large,p['gates'])==result['parent'];assert small['initial']['sketches']==large['initial']['sketches'];assert small['coverage']==large['coverage']
   ck=torch.load(folder/f'small-{seed}-512.pt',weights_only=False);previous=torch.load(ROOT/f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt',weights_only=False);assert all(torch.equal(value,previous['model'][name]) for name,value in ck['model'].items())
 assert r['new_optimizer_updates']==4096 and r['reserved_model_queries']==0 and not r['pilot_screen_passed'];out=dict(complete=True,runs=verified,archive_hashes_and_optimizer_counts_verified=True,matched_sampling_replayed=True,small512_exactly_reproduces_v206=True,source_development_and_all_frozen_rollouts_reproduced=True,music_quality_verified=False,promoted=False,trainer_sha256=sha(ROOT/'scripts/train-studio-capacity-v216.py'))
 (ROOT/'training/reports/studio-capacity-v216-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
