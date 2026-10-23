#!/usr/bin/env python3
"""Audit candidate voice source polyphony and quantized contexts, not musical role."""
import argparse,json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.cadence_research_data import read,number,digest
from training.interval_note_model import unpack


def source_chord_members(rows):
    events=[]
    for r in rows:
        if r['staff']!='1' or r['voice']!='1' or r.get('gracenote'):continue
        try:start=number(r['quarterbeats']);duration=number(r['duration_qb'])
        except ValueError:continue
        if duration>0:events.append((start,int(r['midi']),start+duration))
    bad=set();component=[];end=-1
    def flush():
        if len(component)>1:bad.update((s,p) for s,p,_ in component)
    for event in sorted(events):
        if component and event[0]>=end-1e-5:flush();component=[];end=-1
        component.append(event);end=max(end,event[2])
    flush();return bad,len(events)


def audit(folder,repository):
    manifest=json.loads((folder/'manifest.json').read_text());bad={};source_counts={}
    for w in manifest['works']:
        path=repository/'notes'/(w['movement']+'.notes.tsv')
        if digest(path)!=w['notes_sha256']:raise ValueError('Source changed')
        bad[w['movement']],source_counts[w['movement']]=source_chord_members(read(path))
    counts=Counter();affected=Counter();examples=[]
    for split in ('train','validation','test'):
        path=folder/(split+'.jsonl')
        if digest(path)!=manifest['files'][path.name]:raise ValueError('Dataset changed')
        for line in path.open():
            r=json.loads(line);context,target=unpack(r);events=context+[target]
            identities=list(zip(r['source_context_onsets'],[n[2] for n in context]))+[(r['source_target_start'],target[2])]
            contaminated=any(identity in bad[r['song_id']] for identity in identities)
            quantized_overlap=any(a[0]+a[3]>b[0] for a,b in zip(events,events[1:]))
            counts['samples']+=1;counts['source_polyphony_contaminated_windows']+=int(contaminated);counts['quantized_overlap_windows']+=int(quantized_overlap)
            if contaminated or quantized_overlap:
                affected[r['song_id']]+=1
                if len(examples)<20:examples.append(dict(split=split,movement=r['song_id'],target_onset=r['source_target_start'],source_polyphony=contaminated,quantized_overlap=quantized_overlap))
    return dict(dataset_manifest_sha256=digest(folder/'manifest.json'),counts=dict(counts),affected_movements=dict(affected),examples=examples,
                source_voice_note_events=sum(source_counts.values()),
                scope='Detect leakage of original selected-voice overlapping components and quantization overlap; not independent melody-role review',
                limitations=['Staff1voice1 remains a candidate, not verified melody','Passing these checks does not certify musicality or interpret arpeggios as defects'],trained=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('repository',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    r=audit(a.data,a.repository);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(json.dumps(r['counts']))
