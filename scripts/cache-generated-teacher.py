#!/usr/bin/env python3
"""Train-only generated-context teacher labels; unchanged validation preflight, no test queries."""
import collections,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np,torch
from training.train import load_data
from training.exposure_note_model import ExposureNoteModel
from training.multistep_pitch_exposure import generated_pitch_history
from training.generated_teacher_context import observed_only,observed_features
from training.teacher_next_pitch import context_events,predict_pitch
from training.multitrack_backend import MultitrackEngine
from training.temporal_note_model import dataset
spec=importlib.util.spec_from_file_location('cache_helper',Path(__file__).with_name('cache-note-teacher.py'));helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def build(out):
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 manifest,rows,data_hash=load_data('training/data/expanded-repertoire-personal-v16')
 old_manifest,_,_=load_data('training/data/cross-style-replay-personal-v12')
 if manifest['files']['validation.jsonl']!=old_manifest['files']['validation.jsonl']:raise ValueError('Validation roster source changed')
 initial=Path('training/runs/retention-distill-personal-v17/seed-42/retention.pt');student=ExposureNoteModel();student.load_state_dict(torch.load(initial,weights_only=True)['model']);student.eval()
 # Reuse exact old validation roster/predictions. No new teacher test inference.
 old_proof=json.loads(Path('training/data/teacher-distill-personal-v14/report.json').read_text());old_roster=json.loads(Path('training/data/teacher-distill-personal-v14/roster.json').read_text())
 old_validation=Path('training/data/teacher-distill-personal-v14/validation.npz')
 if hashlib.sha256(old_validation.read_bytes()).hexdigest()!=old_proof['validation_cache_sha256']:raise ValueError('Old teacher cache changed')
 with np.load(old_validation,allow_pickle=False) as cache:
  vi=cache['indices'].copy();vl=cache['pitch_logits'].copy()
 if vi.tolist()!=old_roster['validation_indices']:raise ValueError('Validation roster changed')
 selected=[rows['validation'][i] for i in vi];x,y,last,*_=dataset(selected,64)
 with torch.inference_mode():sp=last+student(x)[0].argmax(-1)-127
 actual=last+y[:,0]-127;tp=torch.tensor(vl).argmax(-1);metrics={}
 for style in ('classical','pop_song','traditional_tune'):
  mask=torch.tensor([r['style']==style for r in selected]);metrics[style]=dict(examples=int(mask.sum()),teacher_accuracy=float((tp[mask]==actual[mask]).float().mean()),student_accuracy=float((sp[mask]==actual[mask]).float().mean()))
 passed=sum(v['teacher_accuracy'] for v in metrics.values())>sum(v['student_accuracy'] for v in metrics.values()) and all(v['teacher_accuracy']>=v['student_accuracy'] for v in metrics.values())
 proof=dict(data_hash=data_hash,student_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),validation=metrics,preflight_passed=passed,
            caveat='Teacher superiority checked only on unchanged source validation,not quality certification for altered contexts; pretraining overlap unknown')
 (out/'preflight.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
 if not passed:return
 eligible=[i for i,r in enumerate(rows['train']) if r['context_notes']>=4]
 indices_local,_=helper.select([rows['train'][i] for i in eligible],96);indices=[eligible[i] for i in indices_local]
 chosen=[rows['train'][i] for i in indices];x=torch.tensor([observed_features(r) for r in chosen])
 augmented,_,counts=generated_pitch_history(student,x,torch.zeros(len(x),4,dtype=torch.long),3)
 generated=[observed_only(r,augmented[j,:r['context_notes'],0].tolist()) for j,r in enumerate(chosen)]
 if not torch.equal(torch.tensor([observed_features(r) for r in generated]),augmented):raise ValueError('Teacher and student observed contexts differ')
 for row in generated:context_events(row)
 roster=dict(indices=indices,styles=[r['style'] for r in chosen],data_hash=data_hash,counts=counts,selection='96TRAIN/style,source-group round robin before teacher inference; min4observed notes; seed42v17greedy3pitch suffix; no future tokens in teacher query')
 (out/'roster.json').write_text(json.dumps(roster,indent=2)+'\n')
 engine=MultitrackEngine(Path('training/runs/midi-model-verified/config.json'),Path('training/runs/midi-model-verified/model.safetensors'),'cpu')
 groups=collections.defaultdict(list)
 for i,r in enumerate(generated):groups[r['context_notes']].append(i)
 logits=torch.empty(len(x),128);started=time.perf_counter()
 for n,items in sorted(groups.items()):
  for k in range(0,len(items),4):
   batch=items[k:k+4];z,_=predict_pitch(engine,[generated[i] for i in batch]);logits[batch]=z
  print(json.dumps(dict(context_notes=n,completed=sum(len(v) for key,v in groups.items() if key<=n),total=len(x))),flush=True)
 with torch.inference_mode():s=student(augmented)[0];sl=augmented[torch.arange(len(x)),(augmented[:,:,2]>0).sum(-1)-1,0];student_pitch=sl+s.argmax(-1)-127
 np.savez_compressed(out/'train.npz',indices=np.array(indices),x=augmented.numpy(),teacher_logits=logits.numpy(),last=sl.numpy())
 proof.update(teacher=engine.info,cache_sha256=hashlib.sha256((out/'train.npz').read_bytes()).hexdigest(),cached_train_contexts=len(x),counts=counts,
              teacher_student_top1_agreement=float((logits.argmax(-1)==student_pitch).float().mean()),seconds=time.perf_counter()-started,
              scope='Offline labels of changed TRAINcontexts only; source next note not treated as target; no inference loop guard applied; pitch-only history with source rhythm retained')
 (out/'report.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(cached=len(x),agreement=proof['teacher_student_top1_agreement'])),flush=True)

if __name__=='__main__':build(Path('training/data/generated-teacher-personal-v20'))
