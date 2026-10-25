"""Time-adjacent note runs. Rests, overlaps and track changes break a run."""
import math


def touching(previous,current,tolerance=1e-6):
    end=float(previous[0])+float(previous[3]);start=float(current[0])
    return previous[1]==current[1] and math.isfinite(end) and math.isfinite(start) and abs(start-end)<=tolerance


def contiguous_groups(notes):
    groups=[]
    for note in notes:
        if not groups or not touching(groups[-1][-1],note):groups.append([])
        groups[-1].append(note)
    return groups


def consecutive_note_run(notes):
    if not notes:return 0
    run=1;last=notes[-1][2]
    for i in range(len(notes)-2,-1,-1):
        if notes[i][2]!=last or not touching(notes[i],notes[i+1]):break
        run+=1
    return run


def connected_pitches(notes):
    groups=contiguous_groups(notes)
    return [n[2] for n in groups[-1]] if groups else []


def checked_run(pitches,notes=None,next_start=None):
    if notes is not None:
        if len(notes)!=len(pitches) or [n[2] for n in notes]!=list(pitches):raise ValueError('音高与时序不一致')
        if next_start is not None and notes and not touching(notes[-1],(next_start,notes[-1][1],notes[-1][2],1,1)):return 0
        return consecutive_note_run(notes)
    # Explicit untimed compatibility path; real inference callers supply notes.
    run=0
    for p in reversed(pitches):
        if p!=pitches[-1]:break
        run+=1
    return run


def project_note_events(notes):
    return [(n['start_beat']*24,0,n['pitch'],n['duration_beats']*24,n['velocity']) for n in sorted(notes,key=lambda n:(n['start_beat'],n['pitch']))][-64:]
