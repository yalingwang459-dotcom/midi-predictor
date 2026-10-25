#!/usr/bin/env python3
"""All seeds, paired continuation and key-shift checks; no test-selected policy."""
import importlib.util,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.pitch_transposition import transpose_examples
spec=importlib.util.spec_from_file_location('diag',Path(__file__).with_name('audit-fresh-model-learning.py'));diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)


def main():
 torch.set_num_threads(1);_,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');runs=[json.loads(Path(f'training/runs/transposition-personal-v27/seed-{s}/evaluation.json').read_text()) for s in (42,43,44)]
 if any(r['data_hash']!=hash_ for r in runs):raise ValueError('Data mismatch')
 es=[e for r in runs for e in r['experiments']];ids=diag.choose(rows['validation']);xx,yy,*_=dataset([rows['validation'][i] for i in ids],64);mask=torch.ones(len(xx),dtype=torch.bool)
 for shift in (-5,-2,0,2,5):mask&=transpose_examples(xx,yy,shift)[2]
 xx=xx[mask];yy=yy[mask]
 for e in es:
  seed=e['seed'];arm=e['arm'];model=FreshNoteModel('attention');model.load_state_dict(torch.load(f'training/runs/transposition-personal-v27/seed-{seed}/{arm}.pt',weights_only=True)['model']);model.eval();probe=[];original=None
  with torch.inference_mode():
   for shift in (0,-5,-2,2,5):
    x,y,valid=transpose_examples(xx,yy,shift)
    if not valid.all():raise ValueError('Eligibility drift')
    last=x[torch.arange(len(x)),(x[:,:,2]>0).sum(-1)-1,0];pred=last+model(x)[0].argmax(-1)-127;target=last+y[:,0]-127
    if shift==0:original=pred
    probe.append(dict(shift=shift,pitch_accuracy=float((pred==target).float().mean()),equivariance=float((pred==original+shift).float().mean())))
  e['validation_transposition_probe']=probe
 summary={}
 for arm in ('control','transpose'):
  group=[e for e in es if e['arm']==arm]
  summary[arm]=dict(selected_epochs=[e['selected_epoch'] for e in group],pitch_accuracy=statistics.mean(e['test']['macro_style_pitch_accuracy'] for e in group),by_style={s:statistics.mean(e['test']['by_style'][s]['pitch_accuracy'] for e in group) for s in ('classical','pop_song','traditional_tune')},last_accuracy=statistics.mean(e['unselected_last_test']['macro_style_pitch_accuracy'] for e in group),shift_equivariance=statistics.mean(p['equivariance'] for e in group for p in e['validation_transposition_probe'] if p['shift']),f5_contiguous_runs=[e['f5_timed']['time_adjacent_stats']['longest_same_pitch_run'] for e in group])
 report=dict(data_hash=hash_,protocol=runs[0]['protocol'],validation_probe_indices=ids,experiments=es,summary=summary,scope='Train-only valid key transposition; original validation model selection; previously inspected frozen test/paired key probes,not fresh musicality/causal/Mac evidence; no output correction or installer',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/transposition-personal-v27-evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
