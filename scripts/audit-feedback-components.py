#!/usr/bin/env python3
"""TRAIN-only causal feedback interventions, not inference fixes or expert labels."""
import hashlib,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.indexed_note_data import IndexedNotes,STYLES
from training.capacity_note_model import CapacityNoteModel
from training.interval_note_model import unpack
from training.temporal_note_model import features
from training.trajectory_diagnostics import trajectory_pattern_summary
ROOT=Path(__file__).resolve().parent.parent

def select(index):
 by_style={s:{} for s in STYLES}
 for i,(style,group,n,*_) in enumerate(index.meta):
  if n<32 or group in by_style[style]:continue
  row=index.row(i);notes,_=unpack(row);timing=row['observed_timing'][-32:]
  if len({t[0] for t in timing})!=1:continue
  by_style[style][group]=i
 chosen=[]
 for style in STYLES:
  for group in sorted(by_style[style],key=lambda g:hashlib.sha256(('v49:'+g).encode()).hexdigest())[:10]:chosen.append(dict(style=style,composition=group,index=by_style[style][group]))
 assert len(chosen)==30
 return chosen

@torch.inference_mode()
def intervention(m,row,pitch_feedback,timing_feedback):
 notes,_=unpack(row);source=notes[-32:];timing=row['observed_timing'][-32:];history=list(source[:8]);phases=[list(t) for t in timing[:8]];committed=[];probabilities=[];choices=[];hits=[]
 for i in range(8,32):
  # The current source target pitch/timing is attached only AFTER prediction.
  z=m(torch.tensor([features(history,phases,64)]));p=z[0][0].softmax(-1);choice=int(p.argmax());pred=history[-1][2]+choice-127;probabilities.append(float(p[127]));choices.append(choice==127)
  if not pitch_feedback and not timing_feedback:hits.append(pred==source[i][2])
  pitch=pred if pitch_feedback else source[i][2]
  if timing_feedback:
   gap=int(z[1][0,:49].argmax());dur=1+int(z[2][0,1:97].argmax());vel=min(127,int(z[3].argmax())*8+4);onset=history[-1][0]+history[-1][3]+gap;mid,phase=phases[-1];n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];beat=[mid,(phase+history[-1][3]+gap)%(n*96//d)]
  else:onset,_,_,dur,vel=source[i];gap=max(0,onset-history[-1][0]-history[-1][3]);beat=list(timing[i])
  event=(onset,0,pitch,dur,vel);committed.append([pitch-history[-1][2]+127,gap,dur,vel//8]);history.append(event);phases.append(beat)
 out=dict(top1_repeat_rate=statistics.mean(choices),mean_repeat_probability=statistics.mean(probabilities),source_teacher_forced_pitch_match=statistics.mean(hits) if hits else None)
 # Only model-pitch branches are generated continuations. Oracle-injected source
 # pitches must never be represented as a successfully generated melody.
 if pitch_feedback:out['generated_pitch_patterns']=trajectory_pattern_summary(committed)
 return out

def main():
 torch.set_num_threads(1);folder=ROOT/'training/data/repertoire-cleared-personal-v45';manifest=json.loads((folder/'manifest.json').read_text());index=IndexedNotes(folder/'train.jsonl',manifest['files']['train.jsonl']);fixed=select(index);out=ROOT/'training/runs/feedback-components-v49';out.mkdir(exist_ok=False);(out/'frozen-source-prompts.json').write_text(json.dumps(fixed,indent=2)+'\n');runs=[]
 for seed in (42,43,44):
  for variant,cp in [('v46_expanded',ROOT/f'training/runs/expanded-repertoire-v46/{seed}-expanded.pt'),('v48_native',ROOT/f'training/runs/native-context-v48/{seed}-native_context.pt')]:
   state=torch.load(cp,weights_only=True);m=CapacityNoteModel(160);m.load_state_dict(state['model'],strict=True);m.eval();results={}
   for name,pitch,timing in [('source_history',False,False),('pitch_only_feedback',True,False),('nonpitch_only_feedback',False,True),('full_feedback',True,True)]:
    values=[dict(**c,result=intervention(m,index.row(c['index']),pitch,timing)) for c in fixed];summary=dict(mean_top1_repeat_rate=statistics.mean(v['result']['top1_repeat_rate'] for v in values),mean_repeat_probability=statistics.mean(v['result']['mean_repeat_probability'] for v in values))
    if pitch:
     stats=[v['result']['generated_pitch_patterns']['attack_order'] for v in values];summary.update(same24=sum(s['same_pitch']==24 for s in stats),same_ge8=sum(s['same_pitch']>=8 for s in stats),alternating_ge8=sum(s['alternating_pitch']>=8 for s in stats))
    else:summary['teacher_forced_pitch_match']=statistics.mean(v['result']['source_teacher_forced_pitch_match'] for v in values) if not timing else None
    results[name]=dict(summary=summary,cases=values)
   item=dict(seed=seed,variant=variant,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),branches=results);runs.append(item);print(json.dumps(dict(seed=seed,variant=variant,summary={k:v['summary'] for k,v in results.items()})),flush=True)
 report=dict(source_split='TRAIN',source_prompts=fixed,runs=runs,optimizer_updates=0,installed_in_desktop=False,scope='Thirty TRAINcontexts source-hash selected before inference, last32source notes split8observed+24intervened, single unchanged meter. Source rhythm/pitches injected AFTER each prediction are privileged diagnostic interventions, never product inference or invented targets on generated histories. Only fully source-history branch has source next-pitch accuracy. Model-pitch branches have loop statistics; oracle-pitch branches are not generated continuations. No new generalization/causal universality claim or musicality certification; no TESTaccess.')
 (ROOT/'training/reports/feedback-components-v49-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
