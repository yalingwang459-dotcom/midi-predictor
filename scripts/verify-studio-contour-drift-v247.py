"""Independently rebuild source tails/labels and selected probability queries."""
import json,gzip,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates
from training.solo_flute_trial import admit_solo
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes

def tail(p):
 ds=[b-a for a,b in zip(p,p[1:])]
 if not ds or ds[-1]==0:return 0,0
 sign=1 if ds[-1]>0 else -1;count=0
 for d in reversed(ds):
  if d*sign<=0:break
  count+=1
 return sign,count

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-contour-drift-v247-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-contour-drift-v247.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];base=json.loads((ROOT/'training/reports/studio-gap-probability-v246-protocol.json').read_text());v=base['vocab'];old,_,_=load_candidates(ROOT);lines=old+admit_solo(ROOT);source_rows=generated_rows=replays=0
 with torch.inference_mode():
  for run in r['runs']:
   assert sha(ROOT/run['path'])==run['sha256'];assert sha(ROOT/run['trace_path'])==run['trace_sha256'];rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()));assert len(rows)==6962+288;m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/run['path'],weights_only=False)['model']);m.eval()
   for row in rows:
    if row['kind']!='source':continue
    l=lines[row['line']];i=row['position'];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);pitches=[x['pitch'] for x in notes];sign,n=tail(pitches);target=l['notes'][i+1]['pitch']-l['notes'][i]['pitch'];assert row['tail_sign']==sign and row['tail_run']==n and row['target_interval']==target;assert row['source_exits_tail']==bool(sign and target*sign<=0);assert row['source_reverses_tail']==bool(sign and target*sign<0);assert row['exact_pitch_correct']==(row['modal_interval']==target);source_rows+=1
    if i not in (0,len(l['targets'])//2,len(l['targets'])-1):continue
    _,z=m.cache_init(midi_note_history(notes,l['meter']));values=z[0][0].double().tolist();maximum=max(values);weights=[math.exp(x-maximum) for x in values];total=sum(weights);probs=[w/total for w in weights];assert max(range(255),key=lambda k:probs[k])-127==row['modal_interval'];assert abs(probs[target+127]-row['target_probability'])<1e-6;mass=[sum(probs[:127]),probs[127],sum(probs[128:])];assert max(abs(a-b) for a,b in zip(mass,row['sign_mass']))<1e-6;replays+=1
   for sm in run['summary']:
    lo,hi=sm['run_range'];xs=[x for x in rows if x['kind']==sm['kind'] and lo<=x['tail_run']<=hi];assert sm['queries']==len(xs);assert sm['continues_tail']==sum(x['continues_tail'] for x in xs);assert sm['modal_sign_disagreement']==sum(x['modal_note_disagrees_with_modal_sign'] for x in xs)
    if sm['kind']=='source':assert sm['source_exits']==sum(x['source_exits_tail'] for x in xs)
   assert next(s for s in run['summary'] if s['kind']=='generated' and s['run_range']==[0,999])['queries']==288
   native=json.loads((ROOT/'training/reports/studio-gap-probability-v246.json').read_text());tr=next(x for x in native['runs'] if x['arm']==run['arm'] and x['seed']==run['seed']);original=json.loads(gzip.decompress((ROOT/tr['trace_path']).read_bytes()))
   for trace in original:
    if trace['mode']!='greedy':continue
    case=base['cases'][trace['case_index']];notes=[dict(pitch=q,start_beat=i*.5,duration_beats=.5,velocity=80) for i,q in enumerate(case['pitches'])]
    for step,event in enumerate(trace['events']):
     row=next(x for x in rows if x['kind']=='generated' and x['case_index']==trace['case_index'] and x['step']==step);assert (row['tail_sign'],row['tail_run'])==tail([n['pitch'] for n in notes]);_,z=m.cache_init(midi_note_history(notes,[4,4]));probs=z[0][0].double().softmax(-1);assert int(probs.argmax())-127==row['modal_interval'];assert max(abs(a-b) for a,b in zip([float(probs[:127].sum()),float(probs[127]),float(probs[128:].sum())],row['sign_mass']))<1e-8
     for a in row['ablations']:
      _,zz=m.cache_init(midi_note_history(notes[-a['requested_length']:],[4,4]));q=zz[0][0].double().softmax(-1);assert int(q.argmax())-127==a['modal_interval'];assert abs(float((probs-q).abs().sum())/2-a['total_variation'])<1e-8
     generated_rows+=1;notes.append(event)
 out=dict(complete=True,protocol_sha256=sha(pp),report_sha256=sha(rp),all_source_labels_and_tail_runs_verified=source_rows,independent_source_full_history_probability_replays=replays,all_generated_full_and_suffix_queries_reproduced=generated_rows,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-contour-drift-v247-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
