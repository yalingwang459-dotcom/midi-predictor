"""Recover all fixed register-trial checkpoints and reproduce causal evaluation."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,prepare_line,source_scores,dev_scores,sketch_rollouts,LENGTHS
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.register_midi_model import RegisterMidiModel,register_parent
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-register-v231';pp=ROOT/'training/reports/studio-register-v231-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-register-v231.json').read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(folder/'recoverable-v231.tar.gz')==r['archive_sha256'];train,dev,_=load_candidates(ROOT);sitt,reserved=admit_repertoire(ROOT);v=p['vocab'];oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab']
 for line in train+sitt+[dev]:prepare_line(line,v)
 groups={}
 for i,line in enumerate(train):groups.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[]
 with tarfile.open(folder/'recoverable-v231.tar.gz') as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parent=torch.load(io.BytesIO(data),weights_only=False)['model'];g=torch.Generator().manual_seed(201000+seed)
   for step in range(512):
    for work in sorted(groups):
     ids=groups[work];li=ids[int(torch.randint(len(ids),(1,),generator=g))];torch.randint(len(train[li]['targets']),(12,),generator=g);torch.randint(len(LENGTHS),(12,),generator=g)
   for arm in p['arms']:
    run=next(x for x in r['runs'] if x['seed']==seed and x['arm']==arm);data=f.extractfile(f'{arm}-{seed}-512.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert torch.equal(g.get_state(),ck['generator']);assert run['changed_requested']==run['changed_actual']==0
    m=RegisterMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),arm=='register');m.load_state_dict(ck['model']);m.eval();assert source_scores(m,train)==run['final']['source'];assert source_scores(m,sitt)==run['final']['new_source'];assert dev_scores(m,dev)==run['final']['development'];assert sketch_rollouts(m,cases,v)==run['final']['sketches'];norm=float(m.rnn.weight_ih_l0[:,35].detach().norm());assert (norm>0) if arm=='register' else norm==0
    verified.append(dict(seed=seed,arm=arm,updates=512,sampled_queries=30720,source_development_and_all_rollouts_reproduced=True,register_column_norm=norm))
    m.load_state_dict(register_parent(expand_parent_heads(parent,oldv,v)));assert sketch_rollouts(m,cases,v)==run['initial']['sketches'];assert source_scores(m,train)==run['initial']['source']
   zero=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='zero');reg=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='register');q=next(x for x in r['per_seed'] if x['seed']==seed);assert evaluate_gate(zero,reg,p['gates'])==q['matched'];assert evaluate_gate(dict(final=reg['initial']),reg,p['gates'])==q['parent'];assert zero['initial']['sketches']==reg['initial']['sketches'];assert zero['coverage']==reg['coverage']
   previous=json.loads((ROOT/'training/reports/studio-repertoire-v206.json').read_text());control=next(x for x in previous['runs'] if x['seed']==seed and x['arm']=='old_only');assert zero['final']==control['final']
 assert r['new_optimizer_updates']==2048 and r['reserved_model_queries']==0;accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] for x in r['per_seed']);assert accepted==r['pilot_screen_passed'];out=dict(complete=True,runs=verified,actual_optimizer_updates=2048,archive_hashes_and_optimizer_steps_verified=True,source_sampling_replayed=True,zero_controls_exactly_reproduce_v206_scores_and_events=True,initial_raw_behavior_equal=True,pilot_effective=accepted,music_quality_verified=False,promoted=False,installed=False)
 (ROOT/'training/reports/studio-register-v231-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
