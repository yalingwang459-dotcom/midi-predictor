"""Lossless-in-note-fields MIDI onset grouping, not melody/chord interpretation."""
from collections import defaultdict
import mido

def read_pitched_event_groups(path):
    midi=mido.MidiFile(path)
    if midi.ticks_per_beat<=0:raise ValueError('SMPTE timing unsupported')
    at=0;active={};notes=[];meta=[];messages=[]
    for message in mido.merge_tracks(midi.tracks):
        at+=message.time;messages.append(dict(tick=at,message=message.dict()))
        if message.is_meta:meta.append(dict(tick=at,message=message.dict()))
        elif message.type=='note_on' and message.velocity:
            key=message.channel,message.note
            if key in active:raise ValueError('Ambiguous same-pitch retrigger; refusing repair')
            if message.channel==9:raise ValueError('Percussion is outside this pitched-source contract')
            active[key]=at,message.velocity
        elif message.type=='note_off' or message.type=='note_on' and not message.velocity:
            key=message.channel,message.note
            if key not in active:raise ValueError('Unmatched note off')
            start,velocity=active.pop(key)
            if at<=start:raise ValueError('Nonpositive played duration')
            notes.append(dict(onset_tick=start,duration_tick=at-start,pitch=message.note,velocity=velocity,channel=message.channel))
    if active or not notes:raise ValueError('Unterminated or empty source')
    notes.sort(key=lambda n:(n['onset_tick'],n['channel'],n['pitch']));groups=defaultdict(list)
    for index,note in enumerate(notes):groups[note['onset_tick']].append(index)
    return dict(ticks_per_quarter=midi.ticks_per_beat,notes=notes,attack_groups=[dict(onset_tick=t,note_indices=ids) for t,ids in groups.items()],meta_messages=meta,merged_messages=messages,track_end_tick=at,scope='Compiled MIDI note fields and simultaneous-onset membership only. Not written durations, formal phrases, chord roots, voice assignment or single-note training targets. Original score and notation trace remain authoritative.')
