#!/usr/bin/env python3
"""Engineering regression on the previously inspected F5 failure; no model retraining/install."""
import argparse,hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import features,dataset
from training.exposure_note_model import ExposureNoteModel
from training.interval_note_model import unpack
from training.pitch_distillation import absolute_pitch_logits
from training.stable_note_sampling import sample_pitch,recover_pitch
from training.contrastive_note_decode import select_note
from training.melody_policy import horizontal_stats
spec=importlib.util.spec_from_file_location('h',Path(__file__).with_name('train-cross-style.py'));h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def rollout(model,row,mode='greedy',seed=0,meter='original',transpose=0):
 notes,_=unpack(row);notes=[(p,t,pitch+transpose,d,v) for p,t,pitch,d,v in notes];timing=[list(t) for t in row['observed_timing']];made=[];trace=[];elapsed=[];old=model.use_beat;model.use_beat=meter!='disabled'
 if meter=='assumed4_4':timing=[[14,round(t*24)%96] for t in row['source_context_onsets']]
 try:
  with torch.inference_mode():
   for step in range(24):
    started=time.perf_counter()
    if mode=='contrastive':note,ts,proof=select_note(model,notes,timing)
    else:
     z=model(torch.tensor([features(notes,timing,64)]));logits=absolute_pitch_logits(z[0],torch.tensor([notes[-1][2]]))[0]
     predicted_start=notes[-1][0]+notes[-1][3]+int(z[1][0,:49].argmax())
     if mode=='recovery':pitch,proof=recover_pitch(logits,notes,timing,seed=seed,next_start=predicted_start)
     elif mode=='sample':pitch,proof=sample_pitch(logits,notes,timing,seed=seed)
     else:pitch=int(logits.argmax());proof=dict(raw_probability=float(logits.softmax(-1)[pitch]))
     gap=int(z[1][0,:49].argmax());duration=1+int(z[2][0,1:97].argmax());velocity=min(127,int(z[3].argmax())*8+4);mid,phase=timing[-1];n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4]
     ts=[mid,(phase+notes[-1][3]+gap)%(n*96//d)];note=(notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,velocity)
    elapsed.append((time.perf_counter()-started)*1000);notes.append(note);timing.append(ts);made.append(note[2]);trace.append(dict(step=step+1,pitch=note[2],duration=note[3],velocity=note[4],meter_id=ts[0],phase=ts[1],choice=proof))
 finally:model.use_beat=old
 return dict(seed=seed,mode=mode,meter=meter,transpose=transpose,generated_pitches=made,stats=horizontal_stats(made,events=notes[-24:]),pitch_sequence_stats=horizontal_stats(made),trace=trace,timing_ms=elapsed)


def one_step(model,rows):
 x,y,last,*_=dataset(rows,64);greedy=[];sample=[];recovery=[]
 with torch.inference_mode():
  for start in range(0,len(x),256):
   outputs=model(x[start:start+256]);z=outputs[0];predicted_gaps=outputs[1][:,:49].argmax(-1);abs_logits=absolute_pitch_logits(z,last[start:start+256]);greedy.extend(abs_logits.argmax(-1).tolist())
   for k,scores in enumerate(abs_logits):
    i=start+k;notes,_=unpack(rows[i]);sample.append(sample_pitch(scores,notes,rows[i]['observed_timing'])[0]);recovery.append(recover_pitch(scores,notes,rows[i]['observed_timing'],next_start=notes[-1][0]+notes[-1][3]+int(predicted_gaps[k]))[0])
 actual=last+y[:,0]-127;result={}
 for mode,pred in (('greedy',greedy),('sample',sample),('recovery',recovery)):
  pred=torch.tensor(pred);per={s:float((pred[torch.tensor([r['style']==s for r in rows])]==actual[torch.tensor([r['style']==s for r in rows])]).float().mean()) for s in h.STYLES}
  actual_repeat=actual==last;pred_repeat=pred==last
  result[mode]=dict(macro_pitch_accuracy=statistics.mean(per.values()),by_style=per,genuine_repeat_recall=float(pred_repeat[actual_repeat].float().mean()),false_repeat_rate=float(pred_repeat[~actual_repeat].float().mean()))
 return result


def main(output):
 torch.set_num_threads(1);_,rows,data_hash=load_data('training/data/expanded-repertoire-personal-v16');row=next(r for r in rows['test'] if r['song_id']=='pop:428' and r['context_notes']>=20);experiments=[]
 for seed in (42,43,44):
  path=Path(f'training/runs/generated-teacher-personal-v20/seed-{seed}/teacher.pt');model=ExposureNoteModel();model.load_state_dict(torch.load(path,weights_only=True)['model']);model.eval()
  baseline=rollout(model,row);meter=[rollout(model,row,meter=m) for m in ('disabled','assumed4_4')];contrastive=rollout(model,row,mode='contrastive');trials=[rollout(model,row,mode='sample',seed=s) for s in range(64)]
  transposed=[rollout(model,row,mode='sample',transpose=t) for t in (-5,-2,2,5)];rescue_trials=[rollout(model,row,mode='recovery',seed=s) for s in range(64)];rescue_transposed=[rollout(model,row,mode='recovery',transpose=t) for t in (-5,-2,2,5)]
  prompts=[]
  for domain in sorted({r['domain'] for r in rows['test']}):
   ids=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:2]
   for ident in ids:
    candidates=[r for r in rows['test'] if r['song_id']==ident];p=next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes']))
    prompts.append(dict(work=ident,result=rollout(model,p,mode='sample'),recovery=rollout(model,p,mode='recovery')))
  e=dict(model_seed=seed,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),greedy=baseline,meter_probes=meter,contrastive=contrastive,sampling=trials,recovery=rescue_trials,recovery_transposed=rescue_transposed,transposed_sampling=transposed,fixed_prompt_sampling=prompts,one_step=one_step(model,rows['test']))
  experiments.append(e);print(json.dumps(dict(seed=seed,loops24=sum(r['stats']['longest_same_pitch_run']==24 for r in trials),worst_run=max(r['stats']['longest_same_pitch_run'] for r in trials),one_step=e['one_step'])),flush=True)
 for e in experiments:
  for key in ('sampling','recovery'):
   for r in e[key][1:]:r.pop('trace',None);r.pop('timing_ms',None)
 report=dict(data_hash=data_hash,experiments=experiments,configuration='sampling:fixed T0.85,top_p0.9,defaultseed0,64seeds/model; recovery:greedy unless time-adjacent observed run>=3ANDpredictednextnote touches last end,rests/overlaps reset,then same sampling,no cap; exploratory second-stage design after blanket sampling accuracy regression; contrastive:alpha0.6,top5; no trained weights or hard cap',
             scope='Known-failure engineering regression,not independent musical quality validation. Sampling changes selection and may reduce exact-next-note accuracy. No guaranteed repetition limit; no new installer or app deployment.',installed_in_desktop=False,music_quality_verified=False)
 summary={mode:dict(macro_pitch_accuracy=statistics.mean(e['one_step'][mode]['macro_pitch_accuracy'] for e in experiments),genuine_repeat_recall=statistics.mean(e['one_step'][mode]['genuine_repeat_recall'] for e in experiments)) for mode in ('greedy','sample','recovery')}
 report['summary']=summary
 output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path('training/reports/f5-contiguous-repetition-v24.json'));main(parser.parse_args().output)
