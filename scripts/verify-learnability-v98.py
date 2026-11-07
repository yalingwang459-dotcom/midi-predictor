#!/usr/bin/env python3
"""Preserve and verify diagnostic-only checkpoints and selected-source mappings."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
from training.learnability_subset import choose_subset,feature_key
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('sanity',ROOT/'scripts/diagnose-learnability-v98.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);expanded=pilot.load_pilot();base=expanded.load_base();p=json.load((ROOT/'training/reports/expanded-corpus-v97-protocol.json').open());path=ROOT/'training/reports/learnability-v98-training.json';r=json.load(path.open());old=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes()).splitlines()];new=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes()).splitlines()];rows=old+new;train=[i for i,x in enumerate(rows) if i>=len(old) or x['canonical_work'] in p['train_work_groups']];views,_,_,hashes=expanded.prepare(rows,base);assert hashes==r['protocol']['source_hashes'];chosen=choose_subset(rows,views,train,32,8);assert len({feature_key(views[i]) for i in chosen})==32;assert [rows[i] for i in chosen]==[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/learnability-v98/selected-records.jsonl.gz').read_bytes()).splitlines()];dv={v:i for i,v in enumerate(p['durations'])};wv={v:i for i,v in enumerate(p['waits'])};x,n,y,a=base.batch(rows,chosen,views,dv,wv)
 for model in r['results']:
  net=MeterWrittenModel(len(p['durations']),len(p['waits']))
  for snapshot in model['snapshots']:
   file=ROOT/snapshot['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==snapshot['weight_sha256'];net.load_state_dict(load_file(str(file)));metrics=base.evaluate(net,rows,chosen,views,dv,wv);expected=next(c['subset_metrics'] for c in model['learning_curve'] if c['updates']==snapshot['updates']);assert metrics==expected
  with torch.no_grad():
   z=masked_heads(net,x,n,a,'relative');pitch=a+z[0].argmax(-1)-127;assert pitch.tolist()==[rows[i]['target']['pitch'] for i in chosen]
  assert all(v>0 for g in model['gradients'] for v in g['pre_clip_gradient_norms'].values());source=ROOT/'training/runs/learnability-v98'/f"seed{model['seed']}-resume.pt";raw=source.read_bytes();target=ROOT/'training/research-archives/learnability-v98'/f"seed{model['seed']}-resume.pt.gz"
  with target.open('wb') as stream:
   with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as zipfile:zipfile.write(raw)
  assert gzip.decompress(target.read_bytes())==raw;model['resume_archive']=str(target.relative_to(ROOT));model['resume_uncompressed_sha256']=hashlib.sha256(raw).hexdigest()
 r['verification']=dict(training_only_subset_reconstructed=True,unique_neural_inputs=32,all_snapshot_hashes_and_metrics_verified=True,final_decoded_pitches_match_all32source_targets_for_both_seeds=True,gradient_flow_positive_for_all_groups=True,resume_archives_verified=True);r['lookup_statistic_scope']='Exact float32neural-input groups only; physical-anchor masks provide extra policy information. Empirical lookup statistic is not a guarantee for a finite model or all decoded policies.';path.write_text(json.dumps(r,indent=2)+'\n');meta=dict(status='DIAGNOSTIC_MEMORIZATION_ONLY_NOT_MUSIC_MODEL',installable=False,music_quality_verified=False,installed=False,report=str(path.relative_to(ROOT)),models=[{k:m[k] for k in ['seed','parameters','snapshots','resume_archive','resume_uncompressed_sha256','decision']} for m in r['results']]);(ROOT/'training/weights/research/learnability-v98.json').write_text(json.dumps(meta,indent=2)+'\n');print(r['verification'])
if __name__=='__main__':main()
