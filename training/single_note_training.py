"""CC0 work-separated next-note supervision. No generated or demo music used."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from .openscore import work_splits, digest, COMMIT
from .midi_data import read_midi, fingerprint
from .tokenizer import TPB, MAX_TICKS, prefix, encode_events, tid


def samples(notes, song_id, program=40, context_notes=16):
    notes=sorted(notes,key=lambda n:(n['start_beat'],n['pitch']))
    # Break at polyphonic/overlapping passages rather than invent a melody by
    # selecting the top note or pretending a chord has a sequential order.
    segment=[]
    for n in notes:
        if segment and n['start_beat'] < segment[-1]['start_beat']+segment[-1]['duration_beats']-1e-5:
            segment=[]
            continue
        if segment:
            context=segment[-context_notes:]
            origin=context[0]['start_beat']
            def event(note):
                return (round((note['start_beat']-origin)*TPB),0,note['pitch'],max(1,round(note['duration_beats']*TPB)),note['velocity'])
            prior=[event(note) for note in context]; target=event(n)
            if all(0<=e[0]<MAX_TICKS and 1<=e[3]<=MAX_TICKS and e[0]+e[3]<=MAX_TICKS for e in prior+[target]):
                record=dict(length_ticks=MAX_TICKS,tempo=120,meter=[4,4],tracks=[dict(program=program,role='melody')])
                # Tempo and meter deliberately omitted as real conditions:
                # prefix fixed here, task is pitch/time interval from note history.
                tokens=prefix(record,'CONTINUE')+encode_events(prior)+[tid('TARGET')]
                yield dict(tokens=tokens+encode_events([target])+[tid('EOS')],target_start=len(tokens),task='NEXT_NOTE',song_id=song_id,
                           previous_pitch=context[-1]['pitch'],target_pitch=n['pitch'],context_notes=len(context))
        segment.append(n)


def prepare(source,output):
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
        for track in song['tracks']:
            if not track['is_drum']:
                rows[split].extend(samples(track['notes'],row['work_id'],track['program']))
        counts[split]+=1
    if any(not r for r in rows.values()):raise ValueError('划分缺少样本')
    output.mkdir(parents=True,exist_ok=True);files={}
    for split,items in rows.items():
        p=output/(split+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in items));files[p.name]=digest(p.read_bytes())
    manifest=dict(version=1,dataset='openscore-single-next-note',license='CC0-1.0',repository=info['repository'],commit=COMMIT,
                  source_manifest_sha256=digest((source/'converted.json').read_bytes()),max_length=100,smoke_only=False,
                  song_counts=dict(counts),sample_counts={s:len(r) for s,r in rows.items()},files=files,
                  style_labels=['Western classical string quartet; independent monophonic runs, not pop/R&B'],
                  conditioning='last 1–16 notes; fixed neutral metadata, no future notes',works=splits)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(prepare(a.source,a.out),indent=2))
