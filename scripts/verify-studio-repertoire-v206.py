#!/usr/bin/env python3
"""Restore source-expansion trial states, reproduce scores and recompute gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,sketch_rollouts,source_scores,load_candidates,prepare_line,make_vocab
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-repertoire-v206.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-repertoire-v206-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz')==p['data_sha256'];assert sha(ROOT/'training/reports/studio-repertoire-v205-verification.json')==p['source_audit_sha256'];archive=ROOT/'training/research-archives/studio-repertoire-v206/recoverable-v206.tar.gz';assert sha(archive)==r['archive_sha256'];oldtrain,dev,_=load_candidates(ROOT);newtrain,reserved=admit_repertoire(ROOT);oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,oldtrain+newtrain)==v
 for line in oldtrain+newtrain:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[];generators={};parents={}
 with tarfile.open(archive) as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parents[seed]=torch.load(io.BytesIO(data),weights_only=False)['model']
  for run in r['runs']:
   data=f.extractfile(f"{run['arm']}-{run['seed']}-512.pt").read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);generators[(run['seed'],run['arm'])]=ck['generator'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval();assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert source_scores(m,oldtrain)==run['final']['source'];assert source_scores(m,newtrain)==run['final']['new_source'];verified.append(dict(seed=run['seed'],arm=run['arm'],updates=512,old_queries=30720 if run['arm']=='old_only' else 15360,new_queries=0 if run['arm']=='old_only' else 15360,all_sketches_old_and_new_source_scores_reproduced=True))
 for seed in p['seeds']:
  a=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='old_only');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='expanded');assert torch.equal(generators[(seed,'old_only')],generators[(seed,'expanded')]);old=RelativeMidiModel(len(oldv['durations']),len(oldv['waits']),len(oldv['deltas']),True);old.load_state_dict(parents[seed]);old.eval();original=sketch_rollouts(old,cases,oldv);initial=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);initial.load_state_dict(expand_parent_heads(parents[seed],oldv,v));initial.eval();assert sketch_rollouts(initial,cases,v)==original==b['initial']['sketches']==a['initial']['sketches'];expected=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']);assert expected==next(x for x in r['per_seed'] if x['seed']==seed)
 assert r['reserved_model_queries']==0;out=dict(actual_optimizer_updates_verified=2048,archive_hashes_optimizer_counts_initial_behavior_source_generator_equality_and_gates_verified=True,runs=verified,reserved_model_queries=0,trainer_sha256=sha(ROOT/'scripts/train-studio-repertoire-v206.py'),admission_helper_sha256=sha(ROOT/'training/repertoire_midi_trial.py'),pilot_effective=r['pilot_screen_passed'],music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-repertoire-v206-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
