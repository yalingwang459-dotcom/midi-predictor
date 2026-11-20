#!/usr/bin/env python3
"""Restore dense-history states, independently replay coverage and recompute gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,sketch_rollouts,source_scores,dev_scores,load_candidates,prepare_line,make_vocab
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate
from training.source_pattern_exits import exit_kind

def replay_dense_coverage(seed,run,train,ck_folder):
 ck=torch.load(ck_folder/f'low_replay-{seed}-512.pt',weights_only=False);g=torch.Generator().manual_seed(201000+seed);dg=torch.Generator().manual_seed(218000+seed);groups={};coverage={k:Counter() for k in ('requested_original','requested_dense','actual_original','actual_dense')};pools={i:[j for j in range(len(line['targets'])) if exit_kind([n['pitch'] for n in line['notes']],j)] for i,line in enumerate(train)};replayed=0
 for i,line in enumerate(train):groups.setdefault(line['work'],[]).append(i)
 for step in range(512):
  for work in sorted(groups):
   choices=groups[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(train[li]['targets']),(12,),generator=g).tolist();lengths=[[1,2,3,4,8,16,32][k] for k in torch.randint(7,(12,),generator=g).tolist()]
   for slot in range(3):
    if lengths[slot]>=4 and pools[li]:
     selected=pools[li][int(torch.randint(len(pools[li]),(1,),generator=dg))]
     if slot==0:
      ids[slot]=selected;replayed+=1;assert ids[slot]>=3 and exit_kind([n['pitch'] for n in train[li]['notes']],ids[slot])
   for index,length in zip(ids,lengths):
    for key in ('requested_original','requested_dense'):coverage[key][str(length)]+=1
    for key in ('actual_original','actual_dense'):coverage[key][str(min(index+1,length))]+=1
 assert {k:dict(v) for k,v in coverage.items()}==run['coverage']==ck['coverage'];assert run['changed_requested']==run['changed_actual']==0;assert torch.equal(g.get_state(),ck['generator']) and torch.equal(dg.get_state(),ck['dense_generator']);return replayed

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-source-exits-v220.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-source-exits-v220-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];control_path=ROOT/'training/reports/studio-repertoire-v206.json';assert sha(control_path)==p['control_report_sha256'];controls=json.loads(control_path.read_text());archive=ROOT/'training/research-archives/studio-source-exits-v220/recoverable-v220.tar.gz';assert sha(archive)==r['archive_sha256'];oldtrain,dev,_=load_candidates(ROOT);newtrain,reserved=admit_repertoire(ROOT);oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,oldtrain+newtrain)==v
 for line in oldtrain+newtrain+[dev]:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[];generators={};new_generators={};parents={}
 with tarfile.open(archive) as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parents[seed]=torch.load(io.BytesIO(data),weights_only=False)['model']
  for run in r['runs']:
   data=f.extractfile(f"{run['arm']}-{run['seed']}-512.pt").read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);generators[(run['seed'],run['arm'])]=ck['generator'];new_generators[(run['seed'],run['arm'])]=ck['new_generator'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval();assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert source_scores(m,oldtrain)==run['final']['source'];assert source_scores(m,newtrain)==run['final']['new_source'];assert dev_scores(m,dev)==run['final']['development'];verified.append(dict(seed=run['seed'],arm=run['arm'],updates=512,old_queries=30720,new_queries=0,all_sketches_old_and_new_source_scores_reproduced=True))
 for seed in p['seeds']:
  a=next(x for x in controls['runs'] if x['seed']==seed and x['arm']=='old_only');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='low_replay');control_ck=torch.load(ROOT/f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt',weights_only=False);assert torch.equal(generators[(seed,'low_replay')],control_ck['generator']) and torch.equal(new_generators[(seed,'low_replay')],control_ck['new_generator']);old=RelativeMidiModel(len(oldv['durations']),len(oldv['waits']),len(oldv['deltas']),True);old.load_state_dict(parents[seed]);old.eval();original=sketch_rollouts(old,cases,oldv);higher=torch.load(ROOT/f'training/research-archives/studio-source-exits-v218/source_exits-{seed}-512.pt',weights_only=False);current=torch.load(ROOT/f'training/research-archives/studio-source-exits-v220/low_replay-{seed}-512.pt',weights_only=False);assert torch.equal(higher['dense_generator'],current['dense_generator']);initial=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);initial.load_state_dict(expand_parent_heads(parents[seed],oldv,v));initial.eval();assert sketch_rollouts(initial,cases,v)==original==b['initial']['sketches']==a['initial']['sketches'];replay_dense_coverage(seed,b,oldtrain,ck_folder=ROOT/'training/research-archives/studio-source-exits-v220');expected=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']);assert expected==next(x for x in r['per_seed'] if x['seed']==seed)
 assert r['reserved_model_queries']==0 and r['reused_control_updates']==0;assert len(r['runs'])==2 and {(x['seed'],x['arm']) for x in r['runs']}=={(17,'low_replay'),(29,'low_replay')};assert r['pilot_screen_passed']==all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] for x in r['per_seed']);out=dict(actual_optimizer_updates_verified=1024,archive_hashes_optimizer_counts_initial_behavior_source_generator_equality_and_gates_verified=True,independent_source_exit_sampling_replay_verified=True,runs=verified,reserved_model_queries=0,trainer_sha256=sha(ROOT/'scripts/train-studio-source-exits-v220.py'),sampler_sha256=sha(ROOT/'training/source_pattern_exits.py'),pilot_effective=r['pilot_screen_passed'],music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-source-exits-v220-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
