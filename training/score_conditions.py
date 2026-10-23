"""Verified source-notation conditions at observed note onsets, no target lookup.
Key signatures are not inferred tonics; slurs are not treated as phrase labels.
"""
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import json
from .openscore import digest,COMMIT
from .midi_data import read_midi
from .single_note_training import samples

UNKNOWN=[0,0,0,385,2,4096] # signature, mode, meter, beat, fermata, sounding-pcs


def sounding_masks(tracks,onsets):
    events=[]
    for t in tracks:
        for n in t['notes']:
            events.append((n['start_beat'],1,n['pitch']%12));events.append((n['start_beat']+n['duration_beats'],-1,n['pitch']%12))
    events.sort(key=lambda e:(e[0],e[1]));active=Counter();out={};i=0
    for at in sorted(set(onsets)):
        while i<len(events) and events[i][0]<=at+1e-7:
            _,change,pc=events[i];active[pc]+=change;i+=1
        out[at]=sum(1<<pc for pc,c in active.items() if c>0)
    return out


def source_annotations(path,source_notes,other_tracks,padding):
    from music21 import converter,key,meter,stream,expressions,harmony,spanner
    score=converter.parse(str(Path(path).resolve()),forceSource=True)
    part=score.parts[0];measures=list(part.getElementsByClass(stream.Measure))
    meta=[];cursor=padding;active_key=0;active_mode=0;active_meter=0;fermata_times=set();coverage=Counter()
    for index,m in enumerate(measures):
        length=float(m.duration.quarterLength)
        marks=sorted(m.recurse().getElementsByClass((key.KeySignature,meter.TimeSignature)),key=lambda x:float(x.getOffsetInHierarchy(m)))
        local=[(0.,active_key,active_mode,active_meter)]
        for mark in marks:
            offset=float(mark.getOffsetInHierarchy(m))
            if isinstance(mark,key.KeySignature):
                if not -7<=mark.sharps<=7:raise ValueError('Unsupported key signature')
                active_key=mark.sharps+8
                active_mode={'major':1,'minor':2}.get(getattr(mark,'mode',None),0)
                coverage['explicit_key_marks']+=1
                if active_mode:coverage['explicit_major_minor_marks']+=1
            else:
                if mark.denominator in (2,4,8,16) and 1<=mark.numerator<=16:active_meter=(mark.numerator-1)*4+(2,4,8,16).index(mark.denominator)+1
                else:active_meter=0
            local.append((offset,active_key,active_mode,active_meter))
        for note in m.recurse().notes:
            if any(isinstance(e,expressions.Fermata) for e in note.expressions):fermata_times.add(round(cursor+float(note.getOffsetInHierarchy(m)),7))
        meta.append(dict(start=cursor,end=cursor+length,pad=padding if index==0 else 0,marks=local))
        cursor+=length
    onsets=[n['start_beat'] for n in source_notes];masks=sounding_masks(other_tracks,onsets)
    starts=[m['start'] for m in meta];result={}
    for at in onsets:
        i=max(0,bisect_right(starts,at+1e-7)-1);m=meta[i];relative=at-m['start']
        marks=[r for r in m['marks'] if r[0]<=relative+1e-7];_,ks,mode,mt=marks[-1] if marks else m['marks'][0]
        phase=round((relative+m['pad'])*24)
        phase=phase if 0<=phase<=384 else 385
        result[at]=[ks,mode,mt,phase,1 if round(at,7) in fermata_times else 0,masks[at]]
        coverage['notes']+=1;coverage['known_signature_notes']+=ks!=0;coverage['known_mode_notes']+=mode!=0;coverage['known_meter_notes']+=mt!=0
    coverage['explicit_fermata_onsets']=len(fermata_times)
    coverage['explicit_chord_symbols']=len(list(score.recurse().getElementsByClass(harmony.ChordSymbol)))
    coverage['slurs_not_used_as_phrase_labels']=sum(isinstance(s,spanner.Slur) for s in part.spannerBundle)
    return result,dict(coverage)


def prepare(source,output,split_manifest):
    source=Path(source);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('输出非空，不覆盖旧语料')
    info=json.loads((source/'converted.json').read_text());old=json.loads(Path(split_manifest).read_text())
    if info['commit']!=COMMIT or info['license']!='CC0-1.0':raise ValueError('Source version/license mismatch')
    works=old['works'];rows={s:[] for s in ('train','validation','test')};coverage=Counter();sources=[]
    for row in info['scores']:
        midi=source/row['midi'];score=source/row['file']
        if digest(midi.read_bytes())!=row['midi_sha256'] or digest(score.read_bytes())!=row['sha256']:raise ValueError('Source hash mismatch')
        song=read_midi(midi)
        if [t['program'] for t in song['tracks']]!=[40,40,41,42]:raise ValueError('Do not guess staff order')
        annotations,counts=source_annotations(score,song['tracks'][0]['notes'],song['tracks'][1:],row['conversion']['pickup_padding_beats'])
        coverage.update(counts);bounds=set(row['conversion'].get('window_boundaries_beats',[]))|{t for t,_ in song['meters'][1:]}|{t for t,_ in song['tempos'][1:]}
        for sample in samples(song['tracks'][0]['notes'],row['work_id'],40,boundaries=bounds):
            sample['score_conditions']=[annotations[t] for t in sample['source_context_onsets']]
            rows[works[row['work_id']]].append(sample)
        sources.append(dict(work=row['work_id'],sha256=row['sha256'],coverage=counts))
        print('Conditioned',row['id'],counts,flush=True)
    output.mkdir(parents=True);files={}
    for split,data in rows.items():
        p=output/(split+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in data));files[p.name]=digest(p.read_bytes())
    manifest={**old,'dataset':'score-conditioned-single-note','dataset_version':4,'files':files,'sample_counts':{s:len(r) for s,r in rows.items()},
      'score_condition_schema':['key signature 1..15, unknown0','explicit mode major1/minor2/unknown0','meter1..64/unknown0','observed onset phase 1/24beat, unknown385','fermata absent0/present1/unknown2','observed other-staff pitch-class bitmask0..4095/unknown4096'],
      'condition_coverage':dict(coverage),'sources':sources,'phrase_position_labels':'unavailable; not fabricated from slurs or bar counts',
      'functional_harmony_labels':'unavailable; sounding pitches are observations, not Roman-numeral labels',
      'causality':'conditions only at observed context-note onsets, never actual target onset or target annotations'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest
