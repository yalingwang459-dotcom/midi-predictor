"""Frozen source versus self-feedback contour diagnosis; no parameter updates."""
import json,gzip,sys,math
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates
from training.solo_flute_trial import admit_solo
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history
from training.contour_probability_audit import describe

def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 torch.set_num_threads(1);basepath=ROOT/'training/reports/studio-gap-probability-v246-protocol.json';base=json.loads(basepath.read_text());traces=json.loads((ROOT/'training/reports/studio-gap-probability-v246.json').read_text());old,_,_=load_candidates(ROOT);new=admit_solo(ROOT);lines=old+new;v=base['vocab'];folder=ROOT/'training/research-archives/studio-contour-drift-v247';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-contour-drift-v247-protocol.json'
 p=dict(date='2026-11-24',models=base['models'],baseline_sha256=sha(basepath),trace_report_sha256=sha(ROOT/'training/reports/studio-gap-probability-v246.json'),source_sha256=[sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),sha(ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz')],source_query_history_length=16,source_positions=6962,generated_cases=12,generated_steps=24,context_ablations=[1,4,16],design='Freeze existing four model checkpoints. Teacher-forced ordinary MIDI source histories of up to16observed notes; genuine next pitch is evaluation label ONLY. Compare saved greedy gap-clock self-feedback traces. Compute true source continuation/exit counts by strict signed tail run, predicted modal note and summed negative/zero/positive probability. At generated histories compare full history versus suffix1/4/16, preserving known durations and meter/phase. Each suffix is a diagnostic query, never substituted for original events or trained as teacher targets. Source spans remain separate. No direction-first decode, new masking, probability resampling, forced turn, invented gold targets, training or reserved/dev queries.',interpretation='Descriptive diagnosis, not causal proof, universal run cap or music acceptance. Comparing self-generated and source histories has distribution/context differences. Source correctness is only fidelity to one composed answer; sign mass disagreement does not make direction-first selection musically correct.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 prepared=[];meta=[]
 for li,l in enumerate(lines):
  for i,t in enumerate(l['targets']):
   notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);prepared.append(prepare_history(midi_note_history(notes,l['meter'])));meta.append((li,i,[n['pitch'] for n in notes],t['pitch_interval']))
 assert len(prepared)==6962;runs=[]
 with torch.inference_mode():
  for spec in p['models']:
   assert sha(ROOT/spec['path'])==spec['sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);m.eval();rows=[]
   for start in range(0,len(prepared),64):
    z=query_histories(m,prepared[start:start+64])[0].double().softmax(-1)
    for j,probs in enumerate(z):
     li,i,pitches,target=meta[start+j];d=describe(probs.tolist(),pitches);sign=d['tail_sign'];rows.append(dict(kind='source',line=li,work=lines[li]['work'],position=i,target_interval=target,target_sign=(target>0)-(target<0),source_exits_tail=bool(sign and target*sign<=0),source_reverses_tail=bool(sign and target*sign<0),target_probability=float(probs[target+127]),exact_pitch_correct=d['modal_interval']==target,**d))
   native=next(x for x in traces['runs'] if x['seed']==spec['seed'] and x['arm']==spec['arm']);assert sha(ROOT/native['trace_path'])==native['trace_sha256'];original=json.loads(gzip.decompress((ROOT/native['trace_path']).read_bytes()));checked=0
   for row in original:
    if row['mode']!='greedy':continue
    case=base['cases'][row['case_index']];notes=[dict(pitch=q,start_beat=i*.5,duration_beats=.5,velocity=80) for i,q in enumerate(case['pitches'])]
    for step,(at,event) in enumerate(zip(row['attempts'],row['events'])):
     _,z=m.cache_init(midi_note_history(notes,[4,4]));assert [int(h[0].argmax()) for h in z]==at['classes'];probs=z[0][0].double().softmax(-1);d=describe(probs.tolist(),[n['pitch'] for n in notes]);ablations=[]
     for length in (1,4,16):
      _,zz=m.cache_init(midi_note_history(notes[-length:],[4,4]));q=zz[0][0].double().softmax(-1);other=describe(q.tolist(),[n['pitch'] for n in notes[-length:]]);ablations.append(dict(length=min(length,len(notes)),requested_length=length,modal_interval=other['modal_interval'],modal_matches_full=other['modal_interval']==d['modal_interval'],total_variation=float((probs-q).abs().sum())/2,sign_mass=other['sign_mass']))
     rows.append(dict(kind='generated',case=case['name'],case_index=row['case_index'],step=step,ablations=ablations,**d));notes.append(event);checked+=1
   assert checked==288
   path=folder/f"{spec['arm']}-{spec['seed']}.json.gz";path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));summaries=[]
   for kind in ('source','generated'):
    for lower,upper in ((0,0),(1,2),(3,5),(6,8),(9,999),(0,999)):
     items=[x for x in rows if x['kind']==kind and lower<=x['tail_run']<=upper];n=len(items);summary=dict(kind=kind,run_range=[lower,upper],queries=n,continues_tail=sum(x['continues_tail'] for x in items),modal_sign_disagreement=sum(x['modal_note_disagrees_with_modal_sign'] for x in items),mean_tail_mass=sum(x['tail_probability'] for x in items if x['tail_probability'] is not None)/max(1,sum(x['tail_sign']!=0 for x in items)),mean_invalid_MIDI_mass=sum(x['invalid_MIDI_mass'] for x in items)/max(1,n))
     if kind=='source':summary.update(source_exits=sum(x['source_exits_tail'] for x in items),exit_pitch_correct=sum(x['source_exits_tail'] and x['exact_pitch_correct'] for x in items),source_continues=sum(bool(x['tail_sign']) and not x['source_exits_tail'] for x in items),continuation_pitch_correct=sum(bool(x['tail_sign']) and not x['source_exits_tail'] and x['exact_pitch_correct'] for x in items),source_repeat_targets=sum(x['target_interval']==0 for x in items),exact_pitch_correct=sum(x['exact_pitch_correct'] for x in items))
     else:summary['ablations']=[dict(length=k,modal_matches=sum(next(a for a in x['ablations'] if a['requested_length']==k)['modal_matches_full'] for x in items),mean_total_variation=sum(next(a for a in x['ablations'] if a['requested_length']==k)['total_variation'] for x in items)/max(1,n)) for k in (1,4,16)]
     summaries.append(summary)
   runs.append(dict(**spec,trace_path=str(path.relative_to(ROOT)),trace_sha256=sha(path),source_queries=6962,generated_full_queries=checked,generated_suffix_queries=checked*3,summary=summaries));print('FINISHED',spec['arm'],spec['seed'],flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),runs=runs,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False);write(ROOT/'training/reports/studio-contour-drift-v247.json',out)
if __name__=='__main__':main()
