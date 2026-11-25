"""Verify saved probe logits/normalization, splits and reported recall/accuracy."""
import json,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];cache=Path('/workspace/pretrained-model-cache/notochord-v282');r=json.loads((ROOT/'training/reports/notochord-v290-probe.json').read_text());p=json.loads((ROOT/'training/reports/notochord-v290-protocol.json').read_text());ids=p['row_ids'];a=load_file(str(cache/'v290-past-only-features.safetensors'));b=load_file(str(cache/'v289-source-features.safetensors'));assert a['row_ids'].tolist()==ids and b['row_ids'].tolist()==list(range(len(b['row_ids'])));assert hashlib.sha256((cache/'v290-past-only-features.safetensors').read_bytes()).hexdigest()==r['past_feature_sha256']
import gzip
rows=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz').read_bytes()));rows=[rows[i] for i in ids];train=[i for i,d in enumerate(rows) if d['split']=='train'];val=[i for i,d in enumerate(rows) if d['split']=='validation'];assert {rows[i]['group'] for i in train}.isdisjoint({rows[i]['group'] for i in val});y=torch.tensor([float(d['kind']=='repeat_exit') for d in rows]);matrices={'past_only':a['features'],'past_only_shuffled_training_labels':a['features'],'gold_time_velocity_conditional':b['features'][ids],'run_length_only':torch.tensor([[float(d['preceding_same_run'])] for d in rows])}
maximum=0
for run in r['results']:
 x=matrices[run['arm']];mean=x[train].mean(0);std=x[train].std(0).clamp_min(.001);c=run['classifier'];prob=torch.nn.functional.linear((x-mean)/std,torch.tensor(c['weight']),torch.tensor(c['bias'])).flatten().sigmoid();reported=torch.tensor(c['probabilities']);diff=float((prob-reported).abs().max());maximum=max(maximum,diff);assert diff<1e-6
 for split,selected in [('train',train),('validation',val)]:
  yy=y[selected];pp=reported[selected];prediction=pp>=.5;pos=yy==1;neg=~pos;exit_recall=float((prediction&pos).sum())/int(pos.sum());continue_recall=float((~prediction&neg).sum())/int(neg.sum());summary=run[split];assert abs(exit_recall-summary['exit_recall'])<1e-10 and abs(continue_recall-summary['continue_recall'])<1e-10;assert abs((exit_recall+continue_recall)/2-summary['balanced_accuracy'])<1e-10
out=dict(complete=True,classifiers_verified=8,saved_coefficients_probabilities_and_recalls_verified=True,max_probability_difference=maximum,train_validation_groups_disjoint=True,diagnostic_only=True,notochord_updates=0)
(ROOT/'training/reports/notochord-v290-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
