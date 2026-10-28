#!/usr/bin/env python3
"""Verify refreshed source provenance and describe validation pitch entropy."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel

def main():
 torch.set_num_threads(1);_,rows,h=load_data('training/data/source-integrity-personal-v29');x=dataset(rows['validation'],64)[0];results=[]
 for seed in (42,43,44):
  root=Path(f'training/runs/trajectory-margin-personal-v35/seed-{seed}');original=torch.load(root/'pairs.pt',weights_only=True);checks=[]
  if original['data_hash']!=h:raise ValueError('Data mismatch')
  for p in sorted(root.glob('*-pairs-epoch-*.pt')):
   c=torch.load(p,weights_only=True)
   assert c['data_hash']==h and c['indices']==original['indices']
   assert torch.equal(c['positive_states'],original['positive_states']) and torch.equal(c['positive_labels'],original['positive_labels'])
   checks.append(dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),changed_alternatives=int((c['negative_labels']!=original['negative_labels']).flatten(1).any(1).sum())))
  assert len(checks)==6
  entropy={}
  for arm,path in [('warm',Path(f'training/runs/trajectory-refresh-personal-v33/seed-{seed}/refreshed-last.pt')),('relative',root/'relative-last.pt'),('absolute',root/'absolute-last.pt')]:
   m=FreshNoteModel();m.load_state_dict(torch.load(path,weights_only=True)['model'],strict=True);m.eval();values=[]
   with torch.inference_mode():
    for start in range(0,len(x),128):
     lp=m(x[start:start+128])[0].log_softmax(-1);values.extend((-(lp.exp()*lp).sum(-1)).tolist())
   entropy[arm]={style:sum(v for v,r in zip(values,rows['validation']) if r['style']==style)/sum(r['style']==style for r in rows['validation']) for style in sorted({r['style'] for r in rows['validation']})}
  results.append(dict(seed=seed,source_paths_preserved=True,refreshes=checks,validation_pitch_entropy_nats=entropy))
 report=dict(data_hash=h,results=results,scope='Source/cache integrity and mean validation pitch-distribution entropy; neither entropy nor source likelihood is a musical-quality score. No parameter or decoder changes.')
 Path('training/reports/trajectory-margin-personal-v35-integrity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([{k:v for k,v in r.items() if k!='refreshes'} for r in results],indent=2))
if __name__=='__main__':main()
