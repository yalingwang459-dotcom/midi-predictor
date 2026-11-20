#!/usr/bin/env python3
"""Verify recoverable relative-input experiment and independently recompute gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,sketch_rollouts,source_scores,load_candidates,prepare_line
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-relative-v203.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-relative-v203-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];refp=ROOT/'training/reports/studio-capacity-v198.json';assert sha(refp)==p['reference_report_sha256'];refs=json.loads(refp.read_text());archive=ROOT/'training/research-archives/studio-relative-v203/recoverable-v203.tar.gz';assert sha(archive)==r['archive_sha256'];v=p['vocab'];cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];train,_,_=load_candidates(ROOT)
 for line in train:prepare_line(line,v)
 verified=[];generators={}
 with tarfile.open(archive) as f:
  for run in r['runs']:
   name=f"{run['arm']}-{run['seed']}-1024.pt";data=f.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp) and ck['relative']==(run['arm']=='relative');assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);generators[(run['seed'],run['arm'])]=ck['generator'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),ck['relative']);m.load_state_dict(ck['model']);m.eval();assert sketch_rollouts(m,cases,v)==run['final']['sketches'];assert source_scores(m,train)==run['final']['source'];verified.append(dict(seed=run['seed'],arm=run['arm'],updates=1024,all_sketches_and_source_scores_reproduced=True))
 for seed in p['seeds']:
  torch.manual_seed(seed);a=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),False);torch.manual_seed(seed);b=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()));assert torch.equal(generators[(seed,'absolute')],generators[(seed,'relative')]);old=torch.load(ROOT/f'training/research-archives/studio-corpus-v201/seed-{seed}-1024.pt',weights_only=False);assert torch.equal(generators[(seed,'absolute')],old['generator']);a=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='absolute');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='relative');ref=next(x for x in refs['results'] if x['seed']==seed and x['arm']=='control48');expected=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),prior=evaluate_gate(ref,b,p['gates']));assert expected==next(x for x in r['per_seed'] if x['seed']==seed)
 out=dict(actual_optimizer_updates_verified=4096,torch_version=torch.__version__,archive_hashes_optimizer_counts_initial_states_query_generator_equality_and_gates_verified=True,runs=verified,trainer_sha256=sha(ROOT/'scripts/train-studio-relative-v203.py'),model_sha256=sha(ROOT/'training/relative_midi_model.py'),pilot_effective=r['pilot_screen_passed'],music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-relative-v203-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
