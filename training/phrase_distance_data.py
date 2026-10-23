"""Personal NC-SA research: distance to an explicitly paired phrase closing marker."""
import json,hashlib
from collections import Counter
from pathlib import Path
from .cadence_research_data import read,number,digest,REVISION


def paired_spans(labels,measures):
    counts=Counter();markers={};barriers=[];unknown_mc=set()
    for m in measures:
        try:start=number(m['quarterbeats']);end=start+number(m['duration_qb'])
        except ValueError:unknown_mc.add(int(m['mc']));continue
        if m['next'] not in ('',str(int(m['mc'])+1)) or 'end' in m['repeats'].lower():barriers.append(end)
        if 'start' in m['repeats'].lower():barriers.append(start)
    for r in labels:
        marker=r.get('phraseend','')
        if not marker:continue
        try:onset=number(r['quarterbeats'])
        except ValueError:unknown_mc.add(int(r['mc']));counts['unknown_marker_time']+=1;continue
        key=(int(r['mc']),number(r['mc_onset']),onset)
        markers.setdefault(key,set()).add(marker)
    spans=[];opened=None;tainted=False;previous_mc=0;previous_time=-1
    for (mc,within,onset),values in sorted(markers.items()):
        if any(previous_mc<bad<=mc for bad in unknown_mc):
            opened=None;tainted=False;counts['unknown_measure_reset']+=1
        previous_mc=mc
        if mc in unknown_mc:
            opened=None;tainted=False;counts['unknown_marker_measure_quarantined']+=1;continue
        if onset<previous_time or len(values)!=1 or not values.issubset({'{','}','}{'}):
            opened=None;tainted=True;counts['ambiguous_reset']+=1;continue
        previous_time=onset;marker=next(iter(values))
        if marker=='{':
            if opened is not None or tainted:
                opened=None;tainted=True;counts['nested_open_quarantined']+=1
            else:opened=onset
        else:
            if opened is not None and not tainted and onset>opened:
                if any(opened<b<onset for b in barriers):counts['navigation_crossing_quarantined']+=1
                else:spans.append((opened,onset))
            else:counts['unpaired_close']+=1
            opened=None;tainted=False
            if marker=='}{':opened=onset
    if opened is not None:counts['unclosed_tail']+=1
    return spans,dict(counts)


def distance_label(spans,onset):
    # At a shared end/start marker, supervise the explicit closing boundary first.
    for start,end in spans:
        if start-1e-7<=onset<=end+1e-7:
            distance=max(0,end-onset)
            return 0 if distance<1e-7 else 1 if distance<=2 else 2 if distance<=4 else 3
    return -100


def prepare(source,repository,out):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest['license']!='CC-BY-NC-SA-4.0' or manifest['revision']!=REVISION:raise ValueError('Wrong source')
    all_spans={};audits=[]
    for w in manifest['works']:
        name=w['movement'];mp=repository/'measures'/(name+'.measures.tsv');hp=repository/'harmonies'/(name+'.harmonies.tsv')
        if digest(mp)!=w['measures_sha256'] or digest(hp)!=w['harmonies_sha256']:raise ValueError('Source changed')
        spans,issues=paired_spans(read(hp),read(mp));all_spans[name]=spans
        audits.append(dict(movement=name,split=w['split'],complete_spans=len(spans),issues=issues))
    out.mkdir(parents=True,exist_ok=True);files={};coverage={}
    for split in ('train','validation','test'):
        src=source/(split+'.jsonl')
        if digest(src)!=manifest['files'][src.name]:raise ValueError('Input dataset changed')
        rows=[json.loads(l) for l in src.read_text().splitlines()]
        for r in rows:r['phrase_distance']=distance_label(all_spans[r['song_id']],r['source_target_start'])
        p=out/(split+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows));files[p.name]=digest(p)
        coverage[split]=dict(Counter(str(r['phrase_distance']) for r in rows))
    result=dict(manifest,dataset='phrase-distance-personal-v9',files=files,
                parent_manifest_sha256=digest(source/'manifest.json'),phrase_span_audit=audits,phrase_distance_coverage=coverage,
                auxiliary_definition='At next-note onset: distance in quarter notes to explicitly paired closing marker;0=at end,1=(0,2],2=(2,4],3=>4;unknown=-100',
                phrase_supervision_limits=['Only accepted paired source intervals; blanks/outside remain unknown',
                                          'Annotation-derived marker distance is not independently adjudicated phrase completion',
                                          'Target onset/end used only to construct output labels, never input',
                                          'NC-SA personal noncommercial experiment, no commercial clearance'])
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('repository',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    r=prepare(a.source,a.repository,a.output);print(json.dumps(dict(coverage=r['phrase_distance_coverage'],complete_spans=sum(w['complete_spans'] for w in r['phrase_span_audit'])),indent=2))
