#!/usr/bin/env python3
"""Frozen v115 endpoint errors on a corrected, natural-prevalence TRAIN-source audit pool."""
import gzip,hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import LearnedEndModel,view_batch

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(rows,ids,predictions,probabilities):
 positive=[i for i in ids if rows[i]['label']==1];negative=[i for i in ids if rows[i]['label']==0];tp=sum(predictions[i] for i in positive);fp=sum(predictions[i] for i in negative);near=[i for i in negative if rows[i]['near_end']];far=[i for i in negative if not rows[i]['near_end']]
 return dict(n=len(ids),actual_ends=len(positive),true_end_predictions=tp,false_end_predictions=fp,end_recall=tp/len(positive) if positive else None,continue_false_end_rate=fp/len(negative) if negative else None,end_precision=tp/(tp+fp) if tp+fp else None,near_end_continue_n=len(near),near_end_false_ends=sum(predictions[i] for i in near),far_continue_n=len(far),far_false_ends=sum(predictions[i] for i in far),mean_end_probability=sum(probabilities[i] for i in ids)/len(ids) if ids else None)
def score(model,rows):
 predictions=[];probabilities=[];model.eval()
 with torch.no_grad():
  for start in range(0,len(rows),128):
   x,n=view_batch([r['view'] for r in rows[start:start+128]]);model(x,n);predictions.extend(model.last_end.argmax(-1).tolist());probabilities.extend(model.last_end.softmax(-1)[:,1].tolist())
 return predictions,probabilities

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);prepfile=ROOT/'training/reports/terminal-contexts-v116-preparation.json';prep=json.loads(prepfile.read_text());archive=ROOT/prep['archive'];raw=gzip.decompress(archive.read_bytes());assert hashlib.sha256(raw).hexdigest()==prep['uncompressed_sha256'];rows=[json.loads(s) for s in raw.splitlines()];trained=json.loads((ROOT/'training/reports/learned-end-v115-training.json').read_text());assert trained['complete'];ds=trained['protocol']['base_protocol']['durations'];ws=trained['protocol']['base_protocol']['waits'];manifest=dict(status='FROZEN_MODELS_CORRECTED_SOURCE_AUDIT_NOT_TRAINING',preparation_sha256=sha(prepfile),uncompressed_record_sha256=prep['uncompressed_sha256'],models=[{k:a[k] for k in ['seed','variant','weight_path','weight_sha256']} for a in trained['results']],selection='Every natural source-position row from corrected26line/fourfamily pool. ENDargmax fixed, no tuning. All four existing v115models retained, including controls.',limits='Melodies are already in TRAIN;23endlabels were in v115ENDtraining and3are new endpoint annotations. This is a training-data/error audit, not independent generalization or musicality certification. Study29DaCapo is excluded from this pool but prior models/results/checkpoints preserved.',optimizer_updates=0,installed=False);pf=ROOT/'training/reports/terminal-contexts-v116-protocol.json'
 if pf.exists():assert json.loads(pf.read_text())==manifest
 else:pf.write_text(json.dumps(manifest,indent=2)+'\n')
 results=[]
 for arm in trained['results']:
  path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];m=LearnedEndModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));pred,prob=score(m,rows);groups={g:metrics(rows,[i for i,r in enumerate(rows) if r['split_group']==g],pred,prob) for g in sorted({r['split_group'] for r in rows})};new=[i for i,r in enumerate(rows) if r['label']==1 and not r['work'].startswith('KoppraschG:')];result=dict(seed=arm['seed'],variant=arm['variant'],summary=metrics(rows,list(range(len(rows))),pred,prob),per_group=groups,new_three_terminal_labels=dict(n=len(new),recognized=sum(pred[i] for i in new),cases=[dict(work=rows[i]['work'],prediction=pred[i],end_probability=prob[i]) for i in new]),predictions=pred,end_probabilities=prob);results.append(result);assert sha(path)==arm['weight_sha256'];print(arm['seed'],arm['variant'],result['summary'],flush=True)
 (ROOT/'training/reports/terminal-contexts-v116-audit.json').write_text(json.dumps(dict(protocol_sha256=sha(pf),results=results,optimizer_updates=0,weights_unchanged=True,music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
