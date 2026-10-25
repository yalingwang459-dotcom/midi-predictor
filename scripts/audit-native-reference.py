#!/usr/bin/env python3
"""Raw verified full-model one-event reference; no repetition control or sampler."""
import json,hashlib,resource,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.multitrack_backend import MultitrackEngine
from training.teacher_next_pitch import context_events,predict_pitch
from training.native_teacher_event import next_native_event
from training.melody_policy import horizontal_stats


def run():
 torch.set_num_threads(2);_,rows,data_hash=load_data('training/data/expanded-repertoire-personal-v16');selected=[]
 for domain in sorted({r['domain'] for r in rows['test']}):
  ids=sorted({r['song_id'] for r in rows['test'] if r['domain']==domain},key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:2]
  for ident in ids:
   candidates=[r for r in rows['test'] if r['song_id']==ident];selected.append(next((r for r in candidates if r['context_notes']>=20),max(candidates,key=lambda r:r['context_notes'])))
 engine=MultitrackEngine(Path('training/runs/midi-model-verified/config.json'),Path('training/runs/midi-model-verified/model.safetensors'),'cpu');results=[];rejected=[]
 for row in selected:
  try:events,q,end=context_events(row)
  except ValueError as e:rejected.append(dict(work=row['song_id'],reason=str(e)));continue
  first_logits,_=predict_pitch(engine,[row]);made=[];ms=[]
  for i in range(24):
   previous_end=end;started=time.perf_counter();event,q,end,note=next_native_event(engine,events,q,end);ms.append((time.perf_counter()-started)*1000)
   if i==0 and note[2]!=int(first_logits.argmax()):raise ValueError('Native event pitch differs from existing raw teacher protocol')
   if note[0]<previous_end or not 0<=note[2]<=127 or not 1<=note[3]<=64 or not 1<=note[4]<=127:raise ValueError('Invalid native event')
   events.append(event);made.append(note)
  stats=horizontal_stats([n[2] for n in made],events=made);results.append(dict(work=row['song_id'],events=made,time_adjacent_stats=stats,request_ms=ms));print(row['song_id'],stats['longest_same_pitch_run'],flush=True)
 all_ms=[v for r in results for v in r['request_ms']];report=dict(data_hash=data_hash,model=engine.info,results=results,rejected=rejected,
             median_model_event_ms=statistics.median(all_ms),p95_model_event_ms=sorted(all_ms)[max(0,int(.95*len(all_ms))-1)],process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             scope='Full pretrained reference233M,plain greedy8attribute note event,no rule/sampling. Native16ticks vs compact24ticks; timing/velocity generated too. Previously inspected frozen prompts; not fresh listening/generalization. LinuxCPU2threads/model-only,includes loaded research corpus in process RSS,NOTMac/P95 certification.',installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 Path('training/reports/native-reference-personal-v25.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(accepted=len(results),rejected=len(rejected),median_ms=report['median_model_event_ms'],p95_ms=report['p95_model_event_ms'],peak_mib=report['process_peak_rss_mib'])),flush=True)
if __name__=='__main__':run()
