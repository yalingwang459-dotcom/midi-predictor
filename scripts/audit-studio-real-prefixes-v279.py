"""Frozen TRAIN-source prefix roster; real-time self-fed versus actual-source replay."""
import json,gzip,sys,hashlib,importlib.util
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha,flags
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.isolated_pitch_model import IsolatedPitchModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.attack_onset_delta import decode_onset_candidate

def digest_text(text):return hashlib.sha256(text.encode()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-real-prefixes-v279.json';assert not rp.exists(),'Frozen result'
 old,dev,_=load_candidates(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));new=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));lines=old+admit_solo(ROOT)+admit_horn(ROOT)+vocal+new;groups=defaultdict(list)
 for li,l in enumerate(lines):
  if len(l['notes'])>=40:groups[l.get('group',l.get('work'))].append(li)
 roster=[]
 for group,ids in sorted(groups.items()):
  li=min(ids,key=lambda li:digest_text(f'real279|{group}|{li}'));l=lines[li];ns,origin=runtime_window_notes(l['notes'],15,16,l['meter']);reference=[dict(n,start_beat=float(Q(str(n['start_beat']))-Q(origin))) for n in l['notes'][16:40]];roster.append(dict(case=len(roster),group=group,line=li,meter=l['meter'],prefix=ns,reference=reference,reference_flags=flags([n['pitch'] for n in reference])))
 assert len(roster)==26;prior=json.loads((ROOT/'training/reports/studio-isolated-retention-v278.json').read_text());pparent=json.loads((ROOT/'training/reports/studio-isolated-retention-v278-protocol.json').read_text());v=pparent['vocab'];specs=[]
 for seed in (17,29):
  path=ROOT/ f'training/research-archives/studio-lieder-v276/expanded-{seed}-1024.pt';specs.append(dict(seed=seed,arm='parent',path=str(path.relative_to(ROOT)),sha256=sha(path),kind='relative'))
  for arm in ('source_replay','anchored_replay'):
   run=next(x for x in prior['runs'] if x['seed']==seed and x['arm']==arm);path=ROOT/f'training/research-archives/studio-isolated-retention-v278/{arm}-{seed}-256.pt';assert sha(path)==run['checkpoint_sha256'];specs.append(dict(seed=seed,arm=arm,path=str(path.relative_to(ROOT)),sha256=sha(path),kind='isolated'))
 pp=ROOT/'training/reports/studio-real-prefixes-v279-protocol.json';protocol=dict(date='2026-11-25',roster=roster,models=specs,vocab=v,source_admission_sha256=sha(ROOT/'training/reports/studio-corpus-v276-admission.json'),selection='All26TRAINcollection groups with at least40ordinary contiguous notes; pick one line per group by fixedSHA256 real279 group+lineindex, first16observednotes then24source reference notes. No reference flags or model outcomes used in selection; no replacements. Cohort eligibility counts available-length, not music quality.',design='All6frozen endpoints. Primary self-fed raw5headargmax, actualsource meter and observed rectangle durations; source future never enters generated inputs. Separately teacher-force same24actual successors, scoring source pitch fidelity without claiming uniqueness. Incremental cache generation crosschecks full rebuild before EVERYquery. Compare source reference flags as descriptive controls, not universal bans. Fixed Studio range256 as prior trials.',limits='These are TRAINsource collections and source segment beginnings, not new blind/generalization or instrumental listening approval. Reference continuations are not uniquely correct. Ordinary segment cuts omit ties/navigation and broader phrase context. No source retrieval during model inference, new training, heldout opening, changed gate or promotion.',optimizer_updates=0,installed=False)
 pp.write_text(json.dumps(protocol,indent=2)+'\n');traces=[];summaries=[];maxerror=0.
 for spec in specs:
  parent=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True)
  if spec['kind']=='relative':m=parent;m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model'])
  else:m=IsolatedPitchModel(parent);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model'])
  m.eval();cases=[]
  with torch.inference_mode():
   for case in roster:
    notes=[dict(n) for n in case['prefix']];h=midi_note_history(notes,case['meter']);cache,z=m.cache_init(h);generated=[];decisions=[];stop='completed'
    for step in range(24):
     _,rebuilt=m.cache_init(midi_note_history(notes,case['meter']));classes=[int(a[0].argmax()) for a in z]
     for a,b in zip(z,rebuilt):
      error=float((a[0].softmax(-1)-b[0].softmax(-1)).abs().max());maxerror=max(maxerror,error);assert error<2e-5 and int(a[0].argmax())==int(b[0].argmax())
     current=midi_note_history(notes[-1:],case['meter'])[-1]
     try:out=decode_onset_candidate(classes,dict(pitch=current['pitch'],is_grace=False,pending_tie=True,onset_quarters=current['onset_quarters']),v['durations'],v['waits'],v['deltas'])
     except ValueError as e:stop=str(e);break
     if out['onset_quarters'] is None:stop='unsupported_grace_timing';break
     start=float(Q(out['onset_quarters']));duration=float(Q(out['notated_duration_quarters']))
     if start<=notes[-1]['start_beat'] or start+duration>256:stop='outside Studio project range';break
     n=dict(pitch=out['pitch'],start_beat=start,duration_beats=duration,velocity=notes[-1]['velocity']);decisions.append(dict(step=step,classes=classes,p_repeat=float(z[0][0].softmax(-1)[127]),p_selected=float(z[0][0].softmax(-1)[classes[0]])));notes.append(n);generated.append(n)
     event=midi_note_history(notes[-2:],case['meter'])[-1];cache,z=m.cache_advance(cache,event)
    factual=[dict(n) for n in case['prefix']];fc,fz=m.cache_init(midi_note_history(factual,case['meter']));teacher=[]
    for step,target in enumerate(case['reference']):
     interval=target['pitch']-factual[-1]['pitch'];prob=fz[0][0].softmax(-1);pred=int(fz[0][0].argmax())-127;teacher.append(dict(step=step,target_interval=interval,predicted_interval=pred,p_true=float(prob[interval+127])));factual.append(dict(target));event=midi_note_history(factual[-2:],case['meter'])[-1];fc,fz=m.cache_advance(fc,event)
    ps=[n['pitch'] for n in generated];gf=flags(ps);newflags={k:bool(gf[k] and not case['reference_flags'][k]) for k in gf};cases.append(dict(case=case['case'],generated=generated,decisions=decisions,complete24=len(generated)==24,stop=stop,flags=gf,new_vs_reference_flags=newflags,teacher_forced=teacher));print(spec['seed'],spec['arm'],'case',case['case'],'complete',len(generated),'flags',gf,flush=True)
  summary=dict(seed=spec['seed'],arm=spec['arm'],cases=len(cases),complete24=sum(c['complete24'] for c in cases),source_pitch_correct=sum(d['predicted_interval']==d['target_interval'] for c in cases for d in c['teacher_forced']),source_pitch_total=24*len(cases),stops=dict(Counter(c['stop'] for c in cases if not c['complete24'])),flag_counts={k:sum(c['flags'][k] for c in cases) for k in ('same8','alternating8','same_direction12','constant_interval8')},new_vs_reference_counts={k:sum(c['new_vs_reference_flags'][k] for c in cases) for k in ('same8','alternating8','same_direction12','constant_interval8')});summaries.append(summary);traces.append(dict(**spec,cases=cases));print('FINISHED',summary,flush=True)
 folder=ROOT/'training/research-archives/studio-real-prefixes-v279';folder.mkdir(exist_ok=True);tp=folder/'traces.json.gz';tp.write_bytes(gzip.compress(json.dumps(traces,separators=(',',':')).encode(),mtime=0));out=dict(complete=True,protocol_sha256=sha(pp),trace_sha256=sha(tp),cases=len(roster),reference_flag_counts={k:sum(c['reference_flags'][k] for c in roster) for k in ('same8','alternating8','same_direction12','constant_interval8')},runs=summaries,maximum_native_probability_error=maxerror,optimizer_updates=0,music_quality_verified=False,installed=False);rp.write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
