#!/usr/bin/env python3
"""Restore fixed mixture checkpoints and reproduce their scores and frozen gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,sketch_rollouts,source_scores,load_candidates,prepare_line,make_vocab
from training.repertoire_midi_trial import admit_repertoire
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-mixture-v207.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-mixture-v207-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];refp=ROOT/'training/reports/studio-repertoire-v206.json';assert sha(refp)==p['control_report_sha256'];refs=json.loads(refp.read_text());assert sha(ROOT/'training/reports/studio-mixture-v207-source-audit.json')==p['source_distribution_sha256'];assert sha(ROOT/'training/research-archives/studio-repertoire-v205/candidates.json.gz')==p['data_sha256'];assert sha(ROOT/'training/reports/studio-repertoire-v205-verification.json')==p['source_audit_sha256'];archive=ROOT/'training/research-archives/studio-mixture-v207/recoverable-v207.tar.gz';assert sha(archive)==r['archive_sha256'];oldtrain,_,_=load_candidates(ROOT);newtrain,_=admit_repertoire(ROOT);oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,oldtrain+newtrain)==v
 for line in oldtrain+newtrain:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[];gens={};ngens={}
 with tarfile.open(archive) as f:
  for seed in p['seeds']:assert hashlib.sha256(f.extractfile(f'parent-{seed}.pt').read()).hexdigest()==p['parents'][str(seed)]
  for run in r['runs']:
   data=f.extractfile(f"{run['arm']}-{run['seed']}-512.pt").read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);gens[(run['seed'],run['arm'])]=ck['generator'];ngens[(run['seed'],run['arm'])]=ck['new_generator'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval();assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert source_scores(m,oldtrain)==run['final']['source'];assert source_scores(m,newtrain)==run['final']['new_source'];new_per_batch=6 if run['arm']=='ratio_10' else 15;verified.append(dict(seed=run['seed'],arm=run['arm'],updates=512,declared_old_queries=(60-new_per_batch)*512,declared_new_queries=new_per_batch*512,all_frozen_sketches_and_old_new_source_scores_reproduced=True))
 expected=[]
 for seed in p['seeds']:
  control=next(x for x in refs['runs'] if x['seed']==seed and x['arm']=='old_only');ck=torch.load(ROOT/f'training/research-archives/studio-repertoire-v206/expanded-{seed}-512.pt',weights_only=False)
  for arm in p['arms']:
   b=next(x for x in r['runs'] if x['seed']==seed and x['arm']==arm);assert b['initial']==control['initial'];assert torch.equal(gens[(seed,arm)],ck['generator']) and torch.equal(ngens[(seed,arm)],ck['new_generator']);g=dict(seed=seed,arm=arm,matched=evaluate_gate(control,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-control['final']['new_source']['pitch_accuracy']);assert g==next(x for x in r['per_seed'] if x['seed']==seed and x['arm']==arm);expected.append(g)
 settings=[dict(arm=arm,passed=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] and x['new_source_gain']>=.02 for x in expected if x['arm']==arm)) for arm in p['arms']];assert settings==r['per_setting'] and any(s['passed'] for s in settings)==r['pilot_screen_passed'];assert r['reserved_model_queries']==0 and r['reused_control_updates']==0
 out=dict(actual_optimizer_updates_verified=2048,reused_control_updates=0,all_archive_hashes_optimizer_counts_initial_states_source_draws_and_gates_verified=True,runs=verified,trainer_sha256=sha(ROOT/'scripts/train-studio-mixture-v207.py'),per_setting=settings,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-mixture-v207-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
