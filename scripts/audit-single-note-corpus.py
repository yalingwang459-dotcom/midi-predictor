"""Reproduce v1/v2 sample selection and quantify boundary/polyphony contamination.
No training or alteration of released model weights.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.midi_data import read_midi
from training.tokenizer import TPB,MAX_TICKS
from training.openscore import digest,COMMIT
from collections import Counter

def overlapping_ids(notes):
    bad=set();component=[];end=-1
    for i,n in enumerate(notes):
        if component and n['start_beat']>=end-1e-5:
            if len(component)>1:bad.update(component)
            component=[];end=-1
        component.append(i);end=max(end,n['start_beat']+n['duration_beats'])
    if len(component)>1:bad.update(component)
    return bad

def audit_track(notes,boundaries):
    notes=sorted(notes,key=lambda n:(n['start_beat'],n['pitch']));bad=overlapping_ids(notes);segment=[];counts=Counter()
    for i,n in enumerate(notes):
        if segment and n['start_beat']<notes[segment[-1]]['start_beat']+notes[segment[-1]]['duration_beats']-1e-5:
            segment=[];continue
        if segment:
            context=segment[-16:];origin=notes[context[0]]['start_beat']
            selected=[notes[j] for j in context]+[n]
            valid=all(0<=round((e['start_beat']-origin)*TPB)<MAX_TICKS and 1<=max(1,round(e['duration_beats']*TPB))<=MAX_TICKS and round((e['start_beat']-origin)*TPB)+max(1,round(e['duration_beats']*TPB))<=MAX_TICKS for e in selected)
            if valid:
                counts['samples']+=1
                boundary=any(origin<b<=n['start_beat']+n['duration_beats']-1e-6 for b in boundaries)
                overlap=bool(set(context+[i])&bad)
                if boundary:counts['crosses_navigation_or_meter_tempo_boundary']+=1
                if overlap:counts['contains_polyphonic_component_note']+=1
                if boundary or overlap:counts['either_problem']+=1
                if n['start_beat']-notes[context[-1]]['start_beat']-notes[context[-1]]['duration_beats']>2+1e-6:counts['target_rest_exceeds_runtime_two_beats']+=1
        segment.append(i)
    counts['source_notes']=len(notes);counts['polyphonic_source_notes']=len(bad)
    return counts

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
info=json.loads((a.source/'converted.json').read_text());assert info['commit']==COMMIT and info['license']=='CC0-1.0'
counts=Counter();by_staff={};works=[]
for row in info['scores']:
 path=a.source/row['midi'];assert digest(path.read_bytes())==row['midi_sha256']
 song=read_midi(path);bounds=set(row['conversion'].get('window_boundaries_beats',[]))|{t for t,_ in song['meters'][1:]}|{t for t,_ in song['tempos'][1:]}
 wc=Counter()
 for i,t in enumerate(song['tracks']):
  c=audit_track(t['notes'],bounds);counts.update(c);wc.update(c);by_staff.setdefault(str(i),Counter()).update(c)
 works.append(dict(work_id=row['work_id'],counts=dict(wc)))
report=dict(scope='Reproduction of actual old sampler; source-notation navigation boundaries are not necessarily phrase boundaries',
 dataset='CC0 OpenScore StringQuartets',commit=COMMIT,works=len(works),totals=dict(counts),by_staff={k:dict(v) for k,v in by_staff.items()},
 per_work=works,limits=['These are data-quality findings, not a quantified causal attribution of all model failures','All four quartet staves were mixed as note-sequence examples; they are not verified solo melody annotations'],weights_changed=False)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='per_work'},indent=2))
