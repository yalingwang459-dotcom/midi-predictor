#!/usr/bin/env python3
"""Genuine TRAIN repetition/exit retention, never synthetic-history gold labels."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_source_sequence import CausalSourceSequenceModel
from training.causal_pitch_class_sequence import CausalPitchClassSequenceModel
from training.register_written_attack import batch
from training.relative_written_attack import masked_heads
from training.source_motion_categories import observed_motion

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('retention_data158',ROOT/'scripts/train-prefix-memory-v131.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);rows,_,_,_,_,views,_,_,_,_,_,_,_,hashes,purcell=h.setup();pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];long=[i for i in purcell if observed_motion(rows[i]['observed'])['equal_attacks']>=8];assert len(pool)==141 and len(long)==6
 config=json.loads((ROOT/'training/reports/pitch-class-v158-protocol.json').read_text());assert hashes==config['source_hashes'];nd,nw=config['durations'],config['waits'];dv={x:i for i,x in enumerate(nd)};wv={x:i for i,x in enumerate(nw)};results=[]
 for label,path,klass in [('wide256','training/reports/source-interior-v157-training.json',CausalSourceSequenceModel),('octave12','training/reports/pitch-class-v158-training.json',CausalPitchClassSequenceModel)]:
  report=json.loads((ROOT/path).read_text());assert report['complete']
  for r in report['results']:
   if r['arm']!='source_interiors':continue
   weights=ROOT/r['checkpoints'][-1]['weight_path'];assert hashlib.sha256(weights.read_bytes()).hexdigest()==r['checkpoints'][-1]['weight_sha256'];model=klass(len(nd),len(nw));model.load_state_dict(load_file(str(weights)));model.eval()
   for cohort,ids in [('old_repeat_tail',pool),('purcell_equal_tail_including_source_rests',long)]:
    records=[]
    with torch.no_grad():
     for start in range(0,len(ids),128):
      chunk=ids[start:start+128];x,n,y,anchors=batch(rows,chunk,views,dv,wv);z=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([head.argmax(-1) for head in z],-1);p=z[0].softmax(-1)[:,127]
      for j,index in enumerate(chunk):records.append(dict(record_index=index,work=rows[index]['canonical_work'],source_context_last12=rows[index]['observed'][-12:],target=y[j].tolist(),predicted=pred[j].tolist(),repeat_mass=float(p[j])))
    repeats=[v for v in records if v['target'][0]==127];exits=[v for v in records if v['target'][0]!=127];results.append(dict(encoding=label,seed=r['seed'],cohort=cohort,true_repeat_positions=len(repeats),true_repeats_retained=sum(v['predicted'][0]==127 for v in repeats),true_exit_positions=len(exits),true_exits_classified_change=sum(v['predicted'][0]!=127 for v in exits),true_exits_exact_pitch=sum(v['predicted'][0]==v['target'][0] for v in exits),joint_four_head_correct=sum(v['predicted']==v['target'] for v in records),records=records));print(label,r['seed'],cohort,results[-1]['true_repeats_retained'],results[-1]['true_exits_exact_pitch'],flush=True)
 (ROOT/'training/reports/repeat-retention-v158.json').write_text(json.dumps(dict(results=results,optimizer_updates=0,scope='Only genuine TRAIN source contexts; subset-fit regression, not musicality/generalization. Purcell equal tails include real source rests and are not all uninterrupted runs. Change classification differs from exact pitch.',installed=False),indent=2)+'\n')
if __name__=='__main__':main()
