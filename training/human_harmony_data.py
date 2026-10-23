"""Causal note inputs with separate human-analysis supervision, research only."""
import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path
from music21 import bar, chord, converter, meter, note, repeat, tempo
from .single_note_training import samples
from .interval_note_model import unpack
from .tokenizer import tid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_at(events, onset, measure_end):
    """Do not extend labels through measures with no explicit human event."""
    local = [e for e in events if e['quarter_offset'] <= onset + 1e-7
             and e['quarter_offset'] < measure_end]
    return local[-1] if local else None


def extract(score, events, work, *, all_meters=False, context_notes=16):
    part = score.parts[0]
    if not any(s in (part.partName or '').lower() for s in ('voice','singstimme','gesang')):
        raise ValueError('First staff is not explicitly named as a vocal melody')
    bars = list(part.getElementsByClass('Measure'))
    numbers = {m.number:m for m in bars}
    if len(numbers) != len(bars):
        raise ValueError('Ambiguous measure numbering')
    boundaries=set(); allowed=[]; signatures={};previous_signature=None
    for m in bars:
        start=float(m.offset);end=start+float(m.duration.quarterLength)
        ts=m.timeSignature or m.getContextByClass(meter.TimeSignature)
        signature=None if ts is None else (ts.numerator,ts.denominator)
        if signature != previous_signature:
            boundaries.add(start);previous_signature=signature
        if ts is None or not 1<=ts.numerator<=16 or ts.denominator not in (2,4,8,16) or (not all_meters and ts.ratioString != '4/4'):
            boundaries.update((start,end));continue
        allowed.append((start,end,m.number));signatures[m.number]=signature
        for obj in m.recurse():
            if isinstance(obj,(bar.Repeat,repeat.RepeatExpression,tempo.MetronomeMark)):
                boundaries.update((start,end))
    # Merge ties before sampling: a tied continuation is not another performed note.
    part=part.stripTies(inPlace=False)
    notes=[]; dropped=Counter()
    for n in part.flatten().notes:
        start=float(n.offset);duration=float(n.duration.quarterLength)
        if isinstance(n,chord.Chord):
            # Keep every chord member so monophonic_segments drops the full component.
            pitches=[p.midi for p in n.pitches]
        elif isinstance(n,note.Note):
            pitches=[n.pitch.midi]
        else:continue
        if duration<=0:
            dropped['grace_or_zero_duration']+=1;continue
        if duration>4:
            boundaries.update((start,start+duration));dropped['duration_over_four_beats']+=1;continue
        if not any(a<=start+1e-7 and start+duration<=b+1e-7 for a,b,_ in allowed):
            boundaries.update((start,start+duration));dropped['non_4_4_or_cross_bar_note']+=1;continue
        for pitch in pitches:
            notes.append(dict(pitch=pitch,start_beat=start,duration_beats=duration,velocity=80))
    by_measure={}
    for e in events:by_measure.setdefault(e['measure'],[]).append(e)
    rows=[]
    for row in samples(notes,work,program=0,boundaries=boundaries,context_notes=context_notes,trim_context=True):
        prior,target=unpack(row)
        if target[3]>96 or any(n[3]>96 for n in prior):
            continue # quarter tick grid24; desktop duration<=4 beats
        onset=row['source_target_start']
        location=next(((a,b,number) for a,b,number in allowed if a<=onset<b),None)
        if location is None:continue
        a,b,number=location
        label=label_at(by_measure.get(number,[]),onset,b)
        row['auxiliary_target']=None if label is None else dict(key=label['key'],roman=label['figure'])
        # Never place analysis annotations in tokens, context features or runtime inputs.
        row['source_measure']=number
        row['source_meter']=list(signatures[number])
        timing=[]
        for observed in row['source_context_onsets']:
            a0,b0,num0=next((a0,b0,num0) for a0,b0,num0 in allowed if a0<=observed<b0)
            n0,d0=signatures[num0]
            meter_id=(n0-1)*4+(2,4,8,16).index(d0)+1
            phase=round((observed-a0+float(numbers[num0].paddingLeft))*24)
            timing.append([meter_id,min(767,max(0,phase))])
        row['observed_timing']=timing
        n,d=signatures[number];row['tokens'][4]=tid(f'METER_{n}_{d}')
        rows.append(row)
    return rows,dict(dropped)


def prepare(repository,inventory,output,*,all_meters=False, context_notes=16):
    repository=Path(repository);inventory=Path(inventory);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Output directory must be empty')
    info=json.loads(inventory.read_text());rows={s:[] for s in ('train','validation','test')};works=[]
    for entry in info['works']:
        if entry['status']!='aligned':continue
        path=repository/'Corpus/OpenScore-LiederCorpus'/entry['work']/'score.mxl'
        if digest(path)!=entry['score_sha256']:raise ValueError('Score hash mismatch')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');score=converter.parse(str(path))
        try:
            result,dropped=extract(score,entry['events'],entry['work'],all_meters=all_meters,context_notes=context_notes)
            rows[entry['split']].extend(result)
            works.append(dict(work=entry['work'],split=entry['split'],samples=len(result),dropped=dropped))
        except ValueError as exc:
            works.append(dict(work=entry['work'],split=entry['split'],samples=0,excluded=str(exc)))
    if any(not r for r in rows.values()):raise ValueError('Empty split')
    output.mkdir(parents=True,exist_ok=True);files={}
    for split,items in rows.items():
        path=output/(split+'.jsonl');path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in items))
        files[path.name]=digest(path)
    report=dict(context_notes=context_notes,dataset='temporal-note-v3' if context_notes==64 else ('human-harmony-vocal-next-note-multimeter-v2' if all_meters else 'human-harmony-vocal-next-note-v1'),all_meters=all_meters,source_revision=info['revision'],
                inventory_sha256=digest(inventory),license='Adapted analysis CC-BY-SA-4.0; source scores CC0',
                attribution='training/reports/HUMAN-HARMONY-ATTRIBUTION.md',
                sample_counts={s:len(r) for s,r in rows.items()},
                labelled_counts={s:sum(r['auxiliary_target'] is not None for r in items) for s,items in rows.items()},
                files=files,works=works,
                input=f'Only preceding performed melody notes, up to{context_notes}, plus observed onset meter and phase; no analysis or target fields',
                auxiliary='Human key and Roman numeral at target onset are output supervision only',
                limitations=['Vocal parts only; no phrase-position labels; note-only GRU does not consume explicit meter',
                             'Cross-bar tied notes conservatively excluded; navigation/tempo resets',
                             'Velocity fixed80; no expressive dynamics supervision',
                             'Vocal melody corpus is not comprehensive classical or pop composition training',
                             'Same composer may occur across splits; no quality certification'],
                installed_in_desktop=False)
    (output/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('repository');p.add_argument('inventory');p.add_argument('output')
    p.add_argument('--all-meters',action='store_true');p.add_argument('--context-notes',type=int,choices=(16,64),default=16)
    a=p.parse_args();print(json.dumps(prepare(a.repository,a.inventory,a.output,all_meters=a.all_meters,context_notes=a.context_notes),ensure_ascii=False,indent=2))
