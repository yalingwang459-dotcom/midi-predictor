#!/usr/bin/env python3
"""Independent trace checks, full-rebuild replay, and older-context influence audit."""
import gzip,hashlib,json,sys
from itertools import groupby
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history

def fp(notes):return hashlib.sha256(json.dumps(notes,separators=(',',':')).encode()).hexdigest()
def independent_flags(p):
 d=[b-a for a,b in zip(p,p[1:])];same=max((sum(1 for _ in g) for _,g in groupby(p)),default=0);constant=max((sum(1 for _ in g) for k,g in groupby(d) if k),default=0);direction=max((sum(1 for _ in g) for k,g in groupby((v>0)-(v<0) for v in d) if k),default=0)
 return dict(same4=same>=4,same8=same>=8,alternating8=any(p[i]!=p[i+1] and all(p[i+j]==p[i+j%2] for j in range(8)) for i in range(len(p)-7)),constant_interval8=constant>=8,same_direction12=direction>=12)

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-long-context-v212-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-long-context-v212.json';r=json.loads(rp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/native_continuation_probe.py')==p['probe_sha256'];assert sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz')==p['candidate_sha256'];train,dev,_=load_candidates(ROOT);lines=train+[dev];meta={c['id']:c for c in p['cases']};assert len(meta)==len(p['cases'])==108;total=0;replays=0;full_mismatches=[];influence=[];paired=[];reference_rhythm=[]
 expected=[]
 for li,line in enumerate(lines):
  limit=64*line['meter'][0]*4/line['meter'][1];eligible=[i for i in range(3,len(line['notes'])-24) if line['notes'][i+24]['start_beat']+line['notes'][i+24]['duration_beats']<=limit];chosen=sorted({eligible[(len(eligible)-1)*q//4] for q in (1,2,3)})
  for index in chosen:
   for length in (4,16,64,'all'):expected.append((li,index,length))
 assert expected==[(c['line_index'],c['source_index'],c['requested_history']) for c in p['cases']]
 for spec in p['models']:
  assert sha(ROOT/spec['path'])==spec['sha256'];v=spec['vocab'];key=f"{spec['label']}-{spec['seed']}";path=ROOT/f'training/research-archives/studio-long-context-v212/{key}.json.gz';assert sha(path)==r['trace_hashes'][str(path.relative_to(ROOT))];run=json.loads(gzip.decompress(path.read_bytes()));assert run['checkpoint_sha256']==spec['sha256'] and run['protocol_sha256']==sha(pp);assert [x['case'] for x in run['cases']]==list(meta);model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);model.eval();groups={};selected=set()
  for length in (4,16,64,'all'):
   rows=[x for x in run['cases'] if x['requested_history']==length];selected.update((rows[0]['case'],rows[-1]['case']))
  with torch.inference_mode():
   for result in run['cases']:
    case=meta[result['case']];line=lines[case['line_index']];notes=[dict(n) for n in line['notes'][case['window_start']:case['source_index']+1]];assert fp(notes)==case['prefix_sha256'] and len(notes)==case['actual_history'];limit=64*line['meter'][0]*4/line['meter'][1];assert limit==case['native_project_limit'];assert all(n['start_beat']+n['duration_beats']<=limit for n in notes);assert result['pitches']==[e['pitch'] for e in result['events']];assert result['complete24']==(len(result['events'])==24);assert independent_flags(result['pitches'])=={k:result[k] for k in independent_flags(result['pitches'])};overlap=disagreement=0
    for step,(event,raw) in enumerate(zip(result['events'],result['raw'])):
     classes=raw['classes'];last=notes[-1];assert classes[1]==0;expected_start=float(Q(str(last['start_beat']))+Q(v['deltas'][classes[4]]));expected_duration=float(Q(v['durations'][classes[2]]));assert event==dict(pitch=last['pitch']+classes[0]-127,start_beat=expected_start,duration_beats=expected_duration,velocity=last['velocity']);assert 0<=event['pitch']<=127 and event['start_beat']>last['start_beat'] and event['start_beat']+event['duration_beats']<=limit;gap=expected_start-last['start_beat']-last['duration_beats'];wait=float(Q(v['waits'][classes[3]]));assert raw['actual_gap']==gap and raw['wait_head_gap']==wait;assert raw['overlap_with_previous']==(gap < -1e-8);assert raw['timing_head_disagreement']==(abs(max(0.,gap)-wait)>1e-7);overlap+=raw['overlap_with_previous'];disagreement+=raw['timing_head_disagreement']
     if result['case'] in selected:
      _,z=model.cache_init(midi_note_history(notes,line['meter']));actual=[int(h[0].argmax()) for h in z]
      if actual!=classes:full_mismatches.append(dict(model=key,case=result['case'],step=step,cached=classes,full=actual))
     notes.append(event)
    assert overlap==result['overlap_events'] and disagreement==result['timing_head_disagreements'];assert len({x['classes'][2] for x in result['raw']})==result['duration_class_count'];assert len({x['classes'][4] for x in result['raw']})==result['onset_class_count'];total+=1;replays+=result['case'] in selected;groups.setdefault((case['line_index'],case['source_index']),{})[str(case['requested_history'])]=result
    source_future=line['targets'][case['source_index']:case['source_index']+24];reference_rhythm.append(dict(model=key,case=case['id'],source_duration_classes=len({str(Q(t['duration_quarters'])) for t in source_future}),source_onset_classes=len({str(Q(t['onset_delta_quarters'])) for t in source_future}),generated_duration_classes=result['duration_class_count'],generated_onset_classes=result['onset_class_count']))
   for (li,index),group in groups.items():
    probabilities={}
    for length in ('16','64','all'):
     case=meta[group[length]['case']];prefix=lines[li]['notes'][case['window_start']:index+1];_,z=model.cache_init(midi_note_history(prefix,lines[li]['meter']));probabilities[length]=z[0][0].softmax(-1)
    for length in ('16','64'):
     if group[length]['actual_history']==group['all']['actual_history']:continue
     paired.append(dict(model=key,line_index=li,source_index=index,shorter_requested=length,same_pitch_sequence=group[length]['pitches']==group['all']['pitches'],same_event_sequence=group[length]['events']==group['all']['events']));influence.append(dict(model=key,line_index=li,source_index=index,shorter_requested=length,pitch_probability_total_variation=float(.5*(probabilities[length]-probabilities['all']).abs().sum())))
 assert total==r['models']*r['cases_per_model']==648
 out=dict(new_optimizer_updates=0,verified_case_model_probes=total,independent_full_rebuild_trajectory_replays=replays,independent_full_rebuild_class_mismatches=full_mismatches,paired_results=paired,older_context_influence=influence,reference_rhythm_diagnostics=reference_rhythm,scope='Independent source-roster reconstruction, output-class-to-note calculation, meter-specific bounds and event-derived flags; first/last case per model/history replayed with full history at EVERYprediction, independent of cached runner. Additional probability-influence and authored-rhythm comparisons are descriptive post-evaluation diagnostics, not changed acceptance or aesthetic gold. No new weights or promotion.',music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-long-context-v212-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',total,'fullreplays',replays,'cache/full mismatch',len(full_mismatches))
if __name__=='__main__':main()
