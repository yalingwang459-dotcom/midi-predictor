#!/usr/bin/env python3
"""Installed-model short-sketch/caching audit and score-versus-MIDI feature audit.
No optimizer updates, training admission, runtime repairs or Studio changes.
"""
import gzip,hashlib,json,sys,time
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.research_note_backend import ResearchNoteEngine,manifest
from training.visible_current_note import visible_history
from training.score_reference import read_monophonic_midi
CASES=[('step3',[60,62,64]),('step4',[60,62,64,65]),('triad3',[60,64,67]),('descending4',[67,65,64,62]),('repeat3',[60,60,62]),('neighbor4',[60,62,60,62]),('F5step3',[77,79,81]),('F5turn4',[77,79,81,79]),('minor3',[69,72,76]),('phrase4',[60,67,64,65]),('same3',[65,65,65]),('Bb_step4',[70,72,74,75])]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flags(p):
 return dict(same4=any(len(set(p[i:i+4]))==1 for i in range(len(p)-3)),same8=any(len(set(p[i:i+8]))==1 for i in range(len(p)-7)),same24=len(p)>=24 and len(set(p[:24]))==1,alternating8=any(len(set(p[i:i+8]))==2 and all(p[j]==p[j-2] for j in range(i+2,i+8)) for i in range(len(p)-7)),constant_interval8=any(p[i+1]!=p[i] and len({p[j+1]-p[j] for j in range(i,i+8)})==1 for i in range(len(p)-8)))
def benchmark():
 results=[]
 for profile in manifest()['profiles']:
  cached=ResearchNoteEngine(profile);fresh=ResearchNoteEngine(profile)
  for name,pitches in CASES:
   value=dict(task='next_note',note_model=profile,selected_track_id=name,project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id=name,role='melody',instrument='piano',notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(pitches)])]))
   generated=[];errors=[];cache_mismatches=[];max_logit_error=0.;timings=[];steps=[]
   for at in range(24):
    fresh.signature=None;r=None;actual=[]
    for engine in (cached,fresh):
     started=time.perf_counter()
     try:reply=engine.generate(value);actual.append((reply,None));timings.append((time.perf_counter()-started)*1000) if engine is cached else None
     except (ValueError,RuntimeError) as error:actual.append((None,str(error)))
    a,b=actual
    if a[1]!=b[1] or (a[0] is not None and a[0]['notes']!=b[0]['notes']):cache_mismatches.append(dict(step=at,cached_error=a[1],fresh_error=b[1],cached_notes=None if a[0] is None else a[0]['notes'],fresh_notes=None if b[0] is None else b[0]['notes']))
    if cached.logits is not None and fresh.logits is not None:max_logit_error=max(max_logit_error,max(float((x-y).abs().max()) for x,y in zip(cached.logits,fresh.logits)))
    if a[1]:errors.append(a[1]);break
    r=a[0];note=r['notes'][0];generated.append(note['pitch']);steps.append(dict(note=note,raw_classes=r['explanation']['raw_classes'],cache_mode=r['explanation']['backend_mode']));value['project']['tracks'][0]['notes'].append(note)
   result=dict(profile=profile,case=name,prefix=pitches,generated=generated,steps=steps,complete24=len(generated)==24,errors=errors,cache_mismatches=cache_mismatches,max_abs_cache_logit_difference=max_logit_error,mean_engine_request_ms=sum(timings)/len(timings) if timings else None,**flags(generated));results.append(result)
  print('BENCHMARK',profile,'finished',flush=True)
 return results

def midi_audit():
 lines=json.loads(gzip.decompress((ROOT/'training/research-archives/cross-work-v184/candidates.json.gz').read_bytes()))
 extra=json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes()));lines+=extra
 more=json.loads(gzip.decompress((ROOT/'training/research-archives/expanded-sources-v193/candidates.json.gz').read_bytes()));lines+=more
 result=[]
 for line in lines:
  name=line['line']
  if name in ('allemande','corrente','sarabande','bouree'):path=ROOT/f'training/runs/cross-work-v184/{name}-baseline.midi'
  else:
   slug=name.split(':')[0];batch='expanded-sources-v193' if slug.startswith('division-violin') or slug=='purcell-cold-song' else 'cross-composer-v186';path=ROOT/f'training/runs/{batch}/{slug}/primary-baseline.midi'
  if not path.exists():result.append(dict(line=name,excluded='MIDI witness unavailable'));continue
  reference=read_monophonic_midi(path);history=visible_history(line['raw_events']);notes=reference['notes'];assert [e['pitch'] for e in history]==[n['pitch'] for n in notes];tpb=reference['ticks_per_quarter'];counts=Counter();examples=[]
  for i,(event,note) in enumerate(zip(history,notes)):
   meter=next((m for m in reversed(reference['meters']) if m['tick']<=note['onset_tick']),dict(numerator=4,denominator=4));meter=[meter['numerator'],meter['denominator']];bar=Q(meter[0]*4,meter[1]);onset=Q(note['onset_tick'],tpb);duration=Q(note['duration_tick'],tpb)
   mismatches=[]
   checks=dict(current_duration=Q(event['visible_local_duration_quarters'])!=duration,completed_duration=event['known_duration_quarters'] is not None and Q(event['known_duration_quarters'])!=duration,grace_role=event['role']!='note_attack',outgoing_tie=event['visible_outgoing_tie'],meter=event['meter']!=meter,metrical_phase=Q(event['bar_position_quarters'])%bar!=onset%bar)
   if i:checks['onset_delta']=Q(event['onset_quarters'])-Q(history[i-1]['onset_quarters'])!=Q(note['onset_tick']-notes[i-1]['onset_tick'],tpb)
   for key,value in checks.items():
    if value:counts[key]+=1;mismatches.append(key)
   if mismatches and len(examples)<3:examples.append(dict(index=i,pitch=note['pitch'],score_first_duration=event['visible_local_duration_quarters'],MIDI_duration=str(duration),mismatches=mismatches))
  result.append(dict(line=name,attacks=len(notes),midi_sha256=sha(path),midi_path=str(path.relative_to(ROOT)),source_split=line.get('split','historical_train'),mismatches=dict(counts),examples=examples,nonzero_tick_meter_events=sum(m['tick']>0 for m in reference['meters']),note='Score and MIDI pitches identical; features compare their own representations. Not every difference proves a musical error. No training admission or target relabeling here.'))
 return result

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-input-v195';folder.mkdir(exist_ok=True);protocol=dict(date='2026-11-17',profiles=list(manifest()['profiles']),prefixes=[dict(name=n,pitches=p) for n,p in CASES],prefix_duration_beats=.5,prefix_tempo=80,horizon=24,scope='Synthetic user-shaped3/4note sketches, not genuine heldout musicality references. Current installed research weights; actual generate/prepare_history interface; compare incremental cache to full rebuild at each step. No training, model selection, output edits or Studio updates.')
 pp=ROOT/'training/reports/studio-input-v195-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 results=benchmark();source=midi_audit();raw=folder/'sketch-rollouts.json.gz';raw.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0));summary={}
 for profile in manifest()['profiles']:
  cases=[r for r in results if r['profile']==profile];complete=[r for r in cases if r['complete24']];summary[profile]=dict(probes=len(cases),complete24=len(complete),cache_mismatched_steps=sum(len(r['cache_mismatches']) for r in cases),max_abs_cache_logit_difference=max(r['max_abs_cache_logit_difference'] for r in cases),all_flags={k:sum(r[k] for r in cases) for k in flags([])},complete_flags={k:sum(r[k] for r in complete) for k in flags([])},stops=dict(Counter(e for r in cases for e in r['errors'])))
 report=dict(optimizer_updates=0,protocol_sha256=sha(pp),rollouts_sha256=sha(raw),summary=summary,score_MIDI_feature_audit=source,Op50_not_in_feature_audit='Matching original isolated MIDI not located; not assumed identical.',mac_app_or_actual_user_process_accessed=False,music_quality_certified=False,installed=False,promoted=False,scope=protocol['scope'])
 (ROOT/'training/reports/studio-input-v195.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True);print('FEATURE_AUDIT',[(r['line'],r.get('mismatches',{})) for r in source],flush=True)
if __name__=='__main__':main()
