#!/usr/bin/env python3
"""All-seed width pilot report plus serial forward timing after training."""
import hashlib,importlib.util,json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.capacity_note_model import CapacityNoteModel
from training.fresh_note_model import FreshNoteModel
from training.trajectory_diagnostics import repetition_runs
spec=importlib.util.spec_from_file_location('t',Path(__file__).with_name('train-capacity-note.py'));t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)

def structural(raw):
 for p in raw:
  events=p['result']['generated_events'];labels=[[127 if i==0 else n[2]-events[i-1][2]+127,0 if i==0 else n[0]-events[i-1][0]-events[i-1][3],n[3],0] for i,n in enumerate(events)]
  p['result']['structural_runs']=repetition_runs(labels)

def broad(model,prompts):
 raw=[dict(work=r['song_id'],composition=r['composition_id'],style=r['style'],domain=r['domain'],result=t.audit.raw_rollout(model,r)) for r in prompts]
 structural(raw)
 return raw

def main():
 torch.set_num_threads(1);_,rows,dh=load_data('training/data/source-integrity-personal-v29');long_x=dataset([max(rows['validation'],key=lambda r:r['context_notes'])],64)[0]
 prompts=[]
 for work in sorted({r['song_id'] for r in rows['validation']},key=lambda w:hashlib.sha256(w.encode()).hexdigest()):
  candidates=[r for r in rows['validation'] if r['song_id']==work];eligible=[r for r in candidates if r['context_notes']>=20]
  prompts.append(min(eligible,key=lambda r:hashlib.sha256(f"{work}:{r['source_target_start']}".encode()).hexdigest()) if eligible else max(candidates,key=lambda r:r['context_notes']))
 runs=[json.loads(Path(f'training/runs/capacity-note-personal-v39/seed-{seed}/evaluation.json').read_text()) for seed in (42,43,44)]
 if any(r['data_hash']!=dh for r in runs):raise ValueError('Data mismatch')
 experiments=[];integrity=[]
 for run in runs:
  structural(run['reference']['raw'])
  parent=FreshNoteModel();parent.load_state_dict(torch.load(f"training/runs/trajectory-margin-personal-v35/seed-{run['seed']}/absolute-last.pt",weights_only=True)['model'],strict=True)
  run['reference']['broad_validation_raw']=broad(parent,prompts)
  for e in run['experiments']:
   if not all(math.isfinite(log[k]) for log in e['logs'] for k in ('mean_sampled_train_event_loss','validation_nll','validation_accuracy')):raise ValueError('Nonfinite training history')
   for version in ('selected','last'):structural(e[version]['raw'])
   if any(n!=39936 for n in e['samples_per_style'].values()):raise ValueError('Source sampling budget mismatch')
   root=Path(f"training/runs/capacity-note-personal-v39/seed-{e['seed']}");m=CapacityNoteModel(e['width']);path=root/f"width{e['width']}.pt";state=torch.load(path,weights_only=True)
   if state['width']!=e['width'] or state['data_hash']!=dh:raise ValueError('Wrong checkpoint')
   m.load_state_dict(state['model'],strict=True);e['post_training_serial_forward_benchmark']=t.benchmark(m,long_x)
   e['selected']['broad_validation_raw']=broad(m,prompts)
   m.load_state_dict(torch.load(root/f"width{e['width']}-last.pt",weights_only=True)['model'],strict=True);e['last']['broad_validation_raw']=broad(m,prompts)
   integrity.append(dict(seed=e['seed'],width=e['width'],selected_epoch=state['epoch'],parameters=sum(p.numel() for p in m.parameters()),selected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),final_sha256=hashlib.sha256((root/f"width{e['width']}-last.pt").read_bytes()).hexdigest()))
   experiments.append(e)
 summary={}
 for width in (80,160):
  group=[e for e in experiments if e['width']==width]
  if [e['seed'] for e in group]!=[42,43,44]:raise ValueError('Incomplete seeds')
  item=dict(parameters=group[0]['parameters'],selected_epochs=[e['selected_epoch'] for e in group],post_training_serial_forward_p95_ms=[e['post_training_serial_forward_benchmark']['p95_ms'] for e in group])
  for version in ('selected','last'):
   item[version]=dict(macro_test_pitch_match=statistics.mean(e[version]['test']['macro_style_pitch_accuracy'] for e in group),macro_validation_pitch_nll=statistics.mean(e[version]['validation']['macro_style_pitch_nll'] for e in group),native1_validation_source_match=statistics.mean(e[version]['validation_short']['native_context1']['source_match'] for e in group),native1_repeat_prediction=statistics.mean(e[version]['validation_short']['native_context1']['repeat_prediction'] for e in group),worst_same_pitch=max(p['result']['structural_runs']['same_pitch'] for e in group for p in e[version]['raw']),worst_alternation=max(p['result']['structural_runs']['alternating_pitch'] for e in group for p in e[version]['raw']))
   br=[p for e in group for p in e[version]['broad_validation_raw']]
   item[version]['broad_validation_structure']=dict(seed_work_cases=len(br),same_ge8=sum(p['result']['structural_runs']['same_pitch']>=8 for p in br),alternating_ge8=sum(p['result']['structural_runs']['alternating_pitch']>=8 for p in br),worst_same=max(p['result']['structural_runs']['same_pitch'] for p in br),worst_alternation=max(p['result']['structural_runs']['alternating_pitch'] for p in br))
   item[version]['broad_validation_by_style']={style:dict(seed_work_cases=len([p for p in br if p['style']==style]),same_ge8=sum(p['result']['structural_runs']['same_pitch']>=8 for p in br if p['style']==style),alternating_ge8=sum(p['result']['structural_runs']['alternating_pitch']>=8 for p in br if p['style']==style)) for style in sorted({p['style'] for p in br})}
  summary[str(width)]=item
 report=dict(broad_validation_suite=[dict(work=r['song_id'],composition=r['composition_id'],style=r['style'],domain=r['domain'],source_target_start=r['source_target_start']) for r in prompts],data_hash=dh,protocol=runs[0]['protocol'],input_source_sha256={str(r['seed']):r['input_source_sha256'] for r in runs},summary=summary,reference={str(r['seed']):r['reference'] for r in runs},experiments=experiments,integrity=integrity,scope='Fixed-budget encoder-width pilot,not proof of optimum convergence or a unique causal explanation of loops. All parameters trainable,common pretrained inputs only. Full-history matched source supervision,no runtime music rules. Existing repeatedly used test prompts and validation do not establish fresh musical-quality generalization. Forward CPU timings exclude API,features,UI,audio and are not low-end Mac certification.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/capacity-note-personal-v39-evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
