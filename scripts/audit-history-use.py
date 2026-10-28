#!/usr/bin/env python3
"""Validation-only legitimate suffix-context ablation; no training or test mining."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel

@torch.inference_mode()
def predict(m,x):
 return torch.cat([m(x[i:i+128])[0].log_softmax(-1) for i in range(0,len(x),128)])

def summarize(rows,y,full,lp,indices):
 if not indices:return dict(count=0)
 idx=torch.tensor(indices);pred=lp[idx].argmax(-1);target=y[idx,0];matches=pred==target
 changed=target!=127
 return dict(count=len(idx),works=len({rows[i]['song_id'] for i in indices}),source_pitch_accuracy=float(matches.float().mean()),source_pitch_nll=float(-lp[idx].gather(1,target[:,None]).mean()),same_prediction_as_full=float((pred==full[idx].argmax(-1)).float().mean()),mean_kl_full_to_suffix=float((full[idx].exp()*(full[idx]-lp[idx])).sum(-1).mean()),repeat_last_prediction_fraction=float((pred==127).float().mean()),repeat_last_baseline=float((target==127).float().mean()),source_changes_count=int(changed.sum()),repeat_prediction_when_source_changes=float((pred[changed]==127).float().mean()) if changed.any() else None)

def main():
 torch.set_num_threads(1);_,splits,h=load_data('training/data/source-integrity-personal-v29');rows=splits['validation'];data={k:dataset(rows,k) for k in (1,4,16,64)};y=data[64][1]
 for k in data:
  assert torch.equal(data[k][1],y) and torch.equal(data[k][2],data[64][2])
 results=[]
 for seed in (42,43,44):
  ckpt=Path(f'training/runs/trajectory-margin-personal-v35/seed-{seed}/absolute.pt');state=torch.load(ckpt,weights_only=True)
  if state['data_hash']!=h:raise ValueError('Checkpoint/data mismatch')
  m=FreshNoteModel();m.load_state_dict(state['model'],strict=True);m.eval();full=predict(m,data[64][0]);limits={}
  for k in (1,4,16,64):
   lp=full if k==64 else predict(m,data[k][0])
   groups={'all':list(range(len(rows))),'matched_context_ge32':[i for i,r in enumerate(rows) if r['context_notes']>=32],'native_context1':[i for i,r in enumerate(rows) if r['context_notes']==1],'native_context2to4':[i for i,r in enumerate(rows) if 2<=r['context_notes']<=4]}
   groups.update({f'ge32_{style}':[i for i,r in enumerate(rows) if r['context_notes']>=32 and r['style']==style] for style in sorted({r['style'] for r in rows})})
   limits[str(k)]={name:summarize(rows,y,full,lp,ids) for name,ids in groups.items()}
  result=dict(seed=seed,checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),limits=limits);results.append(result)
  print(json.dumps(dict(seed=seed,matched_ge32={k:v['matched_context_ge32'] for k,v in limits.items()})),flush=True)
 report=dict(data_hash=h,split='validation',source_rows=len(rows),matched_ge32_indices=[i for i,r in enumerate(rows) if r['context_notes']>=32],scope='Legitimate suffixes preserve last pitch, source target and observed timing; first boundary interval/gap reset by existing features API and ordinal positional embeddings shift when history is shortened. Hence this tests practical context sensitivity, not an isolated causal estimate of learned long-range composition. No shuffled invalid histories, test mining, training or decoder changes; no musical-quality certification.',experiments=results)
 Path('training/reports/history-use-v36.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
