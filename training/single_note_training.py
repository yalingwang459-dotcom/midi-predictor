"""CC0 work-separated next-note supervision. No generated or demo music used."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from .openscore import work_splits, digest, COMMIT
from .midi_data import read_midi, fingerprint
from .tokenizer import TPB, MAX_TICKS, prefix, encode_events, tid


def monophonic_segments(notes, boundaries=(), max_rest_beats=2):
    """Drop entire overlapping components; never choose a chord's first/last note.
    Respect source navigation/change boundaries, not inferred musical phrases.
    """
    notes=sorted(notes,key=lambda n:(n['start_beat'],n['pitch']))
    boundaries=sorted(set(boundaries));components=[];component=[];end=-1
    for note in notes:
        if component and note['start_beat']>=end-1e-5:
            components.append(component);component=[];end=-1
        component.append(note);end=max(end,note['start_beat']+note['duration_beats'])
    if component:components.append(component)
    segment=[]
    for component in components:
        if len(component)>1:
            if segment:yield segment
            segment=[];continue
        note=component[0];start=note['start_beat'];end=start+note['duration_beats']
        if any(start<b<end-1e-6 for b in boundaries):
            if segment:yield segment
            segment=[];continue
        if segment:
            previous=segment[-1]
            if any(previous['start_beat']<b<=start+1e-6 for b in boundaries) or start-previous['start_beat']-previous['duration_beats']>max_rest_beats+1e-6:
                yield segment;segment=[]
        segment.append(note)
    if segment:yield segment


def samples(notes, song_id, program=40, context_notes=16, *, boundaries=(), max_rest_beats=2, trim_context=False, reject_quantized_overlap=True):
    for segment in monophonic_segments(notes,boundaries,max_rest_beats):
        for index,note in enumerate(segment[1:],1):
            context=segment[max(0,index-context_notes):index]
            if trim_context:
                while len(context)>1 and round((context[-1]['start_beat']+context[-1]['duration_beats']-context[0]['start_beat'])*TPB)>MAX_TICKS-6*TPB:
                    context=context[1:]
            origin=context[0]['start_beat']
            def event(n):
                start=round((n['start_beat']-origin)*TPB)
                end=round((n['start_beat']+n['duration_beats']-origin)*TPB)
                return (start,0,n['pitch'],max(1,end-start),n['velocity'])
            prior=[event(n) for n in context];target=event(note)
            # Sub-grid attacks may round onto one tick. Never train them as
            # simultaneous notes or silently move/merge separate source attacks.
            if reject_quantized_overlap and any(b[0]<a[0]+a[3] for a,b in zip(prior+[target],(prior+[target])[1:])):
                continue
            if all(0<=e[0]<MAX_TICKS and 1<=e[3]<=MAX_TICKS and e[0]+e[3]<=MAX_TICKS for e in prior+[target]):
                record=dict(length_ticks=MAX_TICKS,tempo=120,meter=[4,4],tracks=[dict(program=program,role='melody')])
                tokens=prefix(record,'CONTINUE')+encode_events(prior)+[tid('TARGET')]
                yield dict(tokens=tokens+encode_events([target])+[tid('EOS')],target_start=len(tokens),task='NEXT_NOTE',song_id=song_id,
                           previous_pitch=context[-1]['pitch'],target_pitch=note['pitch'],context_notes=len(context),
                           source_context_start=origin,source_context_onsets=[n['start_beat'] for n in context],source_target_start=note['start_beat'])


def prepare(source,output,*,staff="violin1"):
    if staff not in ('violin1','all'):raise ValueError('声部选择无效')
    source=Path(source);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('输出目录非空')
    info=json.loads((source/'converted.json').read_text())
    if info['commit']!=COMMIT or info['license']!='CC0-1.0':raise ValueError('语料版本或许可不符')
    splits=work_splits([row['work_id'] for row in info['scores']])
    rows={s:[] for s in ('train','validation','test')};seen={};counts=Counter()
    for row in info['scores']:
        path=source/row['midi']
        if digest(path.read_bytes())!=row['midi_sha256']:raise ValueError('MIDI校验失败')
        song=read_midi(path);split=splits[row['work_id']]
        signature=fingerprint(song['tracks'])
        if signature in seen:
            if seen[signature]!=split:raise ValueError('重复音乐跨集合')
            continue
        seen[signature]=split
        boundaries=set(row.get('conversion',{}).get('window_boundaries_beats',[]))
        boundaries.update(t for t,_ in song['meters'][1:]);boundaries.update(t for t,_ in song['tempos'][1:])
        tracks=song['tracks']
        if staff=='violin1':
            if [t['program'] for t in tracks]!=[40,40,41,42]:raise ValueError('源谱声部顺序不符，不猜测主旋律')
            tracks=tracks[:1]
        for track in tracks:
            if not track['is_drum']:
                rows[split].extend(samples(track['notes'],row['work_id'],track['program'],boundaries=boundaries))
        counts[split]+=1
    if any(not r for r in rows.values()):raise ValueError('划分缺少样本')
    output.mkdir(parents=True,exist_ok=True);files={}
    for split,items in rows.items():
        p=output/(split+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in items));files[p.name]=digest(p.read_bytes())
    manifest=dict(version=1,dataset_version=3,dataset='openscore-single-next-note-clean',license='CC0-1.0',repository=info['repository'],commit=COMMIT,
                  source_manifest_sha256=digest((source/'converted.json').read_bytes()),max_length=100,smoke_only=False,
                  song_counts=dict(counts),sample_counts={s:len(r) for s,r in rows.items()},files=files,
                  style_labels=['Western classical string quartet; independent monophonic runs, not pop/R&B'],
                  conditioning='last 1–16 notes; fixed neutral metadata, no future notes',works=splits,
                  quantization='round onset and end relative to same origin, then subtract; no independently rounded duration',
                  staff_selection=staff,role_scope='violin I staff is a melody candidate, not a verified solo melody' if staff=='violin1' else 'all four staff sequences, not solo melody annotations',
                  sample_policy='drop whole overlapping components; reset at declared navigation/tempo/meter boundaries or rest >2 beats; no top-note extraction')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--staff',choices=['violin1','all'],default='violin1')
    a=p.parse_args();print(json.dumps(prepare(a.source,a.out,staff=a.staff),indent=2))
