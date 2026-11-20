#!/usr/bin/env python3
"""Restore contour trial archives, reproduce rollouts, and recompute gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,sketch_rollouts,source_scores,load_candidates,prepare_line
from training.relative_midi_model import RelativeMidiModel
from training.contour_midi_model import ContourMidiModel,expand_contour_parent
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-contour-v204.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-contour-v204-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];refp=ROOT/'training/reports/studio-relative-v203.json';assert sha(refp)==p['reference_report_sha256'];refs=json.loads(refp.read_text());archive=ROOT/'training/research-archives/studio-contour-v204/recoverable-v204.tar.gz';assert sha(archive)==r['archive_sha256'];v=p['vocab'];cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];train,_,_=load_candidates(ROOT)
 for line in train:prepare_line(line,v)
 verified=[];generators={};parents={}
 with tarfile.open(archive) as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parents[seed]=torch.load(io.BytesIO(data),weights_only=False)['model']
  for run in r['runs']:
   data=f.extractfile(f"{run['arm']}-{run['seed']}-512.pt").read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp) and ck['contour']==(run['arm']=='contour');assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);generators[(run['seed'],run['arm'])]=ck['generator'];m=ContourMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),ck['contour']);m.load_state_dict(ck['model']);m.eval();assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert source_scores(m,train)==run['final']['source'];verified.append(dict(seed=run['seed'],arm=run['arm'],updates=512,rollouts_and_source_scores_reproduced=True))
 for seed in p['seeds']:
  old=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);old.load_state_dict(parents[seed]);old.eval();original=sketch_rollouts(old,cases,v)
  for active in (False,True):
   m=ContourMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),active);m.load_state_dict(expand_contour_parent(parents[seed]));m.eval();assert sketch_rollouts(m,cases,v)==original
  assert torch.equal(generators[(seed,'zero')],generators[(seed,'contour')]);a=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='zero');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='contour');ref=next(x for x in refs['runs'] if x['seed']==seed and x['arm']=='relative');expected=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),prior=evaluate_gate(ref,b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']));assert expected==next(x for x in r['per_seed'] if x['seed']==seed)
 out=dict(actual_optimizer_updates_verified=2048,archive_hashes_optimizer_counts_parent_behavior_query_generator_equality_and_gates_verified=True,runs=verified,trainer_sha256=sha(ROOT/'scripts/train-studio-contour-v204.py'),model_sha256=sha(ROOT/'training/contour_midi_model.py'),pilot_effective=r['pilot_screen_passed'],music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-contour-v204-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
